"""Standalone HTTP server for BGE-M3 and reranking on AMD NPU."""

from __future__ import annotations

import os
import threading
from pathlib import Path

from flask import Flask, jsonify, request
from waitress import serve

from hub_runtime.reranking import MODEL_NAME, SEQ, VITIS, Reranker, start_session

from .api.access import command_body, local_admin
from .standalone_embeddings import MODEL as EMBEDDING_NAME
from .standalone_embeddings import BgeM3, register_embeddings

_UNSET = object()


class ModelManager:
    """Only model lifetime and inference. No RAG, document ingestion or database."""

    def __init__(self, root=None, embedder=None):
        self.root = Path(
            root or os.environ.get('NPU_EMBEDDING_DIR', str(Path(__file__).resolve().parents[1] / 'bge-m3'))
        ).expanduser()
        self.lock = threading.RLock()
        self.embedder = embedder

    def get_embedding(self):
        with self.lock:
            return self.embedder

    def load_embedding(self, backend=_UNSET):
        with self.lock:
            # An empty load request keeps a live model or reuses the startup policy.
            if backend is _UNSET:
                if self.embedder is not None:
                    return self.embedder
                backend = os.environ.get('EMBEDDING_BACKEND', 'npu')
            if backend not in ('auto', 'cpu', 'npu'):
                raise ValueError('backend must be auto, cpu or npu')
            if self.embedder is not None and (backend == 'auto' or self.embedder.backend == backend):
                return self.embedder
            # Explicit model switch: release old worker before loading new multi-GB session.
            old, self.embedder = self.embedder, None
            if old is not None:
                old.close()
            if backend == 'auto':
                graph = Path(
                    os.environ.get('EMBEDDING_NPU_GRAPH', str(self.root / 'bge-m3.onnx'))
                ).expanduser()
                if graph.is_file():
                    try:
                        self.embedder = BgeM3(self.root, 'npu')
                        return self.embedder
                    except Exception as exc:
                        print(f'[embeddings] NPU was not verified ({exc}); falling back to CPU', flush=True)
                backend = 'cpu'
            self.embedder = BgeM3(self.root, backend)
            return self.embedder

    def unload_embedding(self):
        with self.lock:
            old, self.embedder = self.embedder, None
            if old is not None:
                old.close()
            return old is not None


def create_app(tokenizer=None, session=None, inputs=(), providers=(), embedder=None, manager=None):
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = int(os.environ.get('HTTP_MAX_BYTES', 32 * 1024 * 1024))
    if manager is None:
        manager = ModelManager(embedder=embedder)
    register_embeddings(app, manager.get_embedding)
    ranker = Reranker(tokenizer, session, inputs, providers)

    def admin_allowed():
        return local_admin(os.environ.get('MODEL_ADMIN_TOKEN'))

    @app.get('/v1/models')
    def models():
        instance = manager.get_embedding()
        return jsonify(
            object='list',
            data=[
                {
                    'id': MODEL_NAME,
                    'object': 'model',
                    'loaded': session is not None,
                    'backend': 'npu' if session is not None else None,
                },
                {
                    'id': EMBEDDING_NAME,
                    'object': 'model',
                    'loaded': instance is not None,
                    'backend': instance.backend if instance else None,
                    'dimensions': 1024,
                },
            ],
        )

    @app.get('/v1/models/<path:model_id>')
    def model_detail(model_id):
        if model_id not in (MODEL_NAME, EMBEDDING_NAME):
            return jsonify(error='Unknown model'), 404
        instance = manager.get_embedding()
        return jsonify(
            id=model_id,
            object='model',
            loaded=(session is not None if model_id == MODEL_NAME else instance is not None),
            details=(instance.status() if model_id == EMBEDDING_NAME and instance else {}),
        )

    @app.post('/admin/embeddings/load')
    def load_embedding():
        if not admin_allowed():
            return jsonify(error='Local model management only / invalid admin token'), 403
        body = command_body()
        if not isinstance(body, dict):
            return jsonify(error='Expected JSON object'), 400
        try:
            instance = manager.load_embedding(body.get('backend', _UNSET))
        except (ValueError, FileNotFoundError) as exc:
            return jsonify(error=str(exc)), 400
        except Exception:
            app.logger.exception('Cannot load BGE-M3')
            return jsonify(error='Model loading failed; check local server log'), 503
        return jsonify(status='ok', **instance.status())

    @app.post('/admin/embeddings/unload')
    def unload_embedding():
        if not admin_allowed():
            return jsonify(error='Local model management only / invalid admin token'), 403
        if command_body() is None:
            return jsonify(error='Expected JSON object'), 400
        return jsonify(status='ok', unloaded=manager.unload_embedding())

    @app.get('/health')
    @app.get('/healthz')
    def health():
        instance = manager.get_embedding()
        if session is None and instance is None:
            return jsonify(error='No loaded models'), 503
        assigned = session is not None and VITIS in providers
        return jsonify(
            status='ok',
            model=MODEL_NAME if session is not None else None,
            npu_assigned=assigned,
            providers=providers,
            seq_length=SEQ,
            batch_size=1,
            reranker={
                'loaded': session is not None,
                'model': MODEL_NAME,
                'npu_assigned': assigned,
                'providers': providers,
            },
            embeddings=instance.status() if instance else {'loaded': False},
        )

    @app.post('/v1/rerank')
    @app.post('/rerank')
    def rerank():
        if session is None:
            return jsonify(error='Reranker is disabled'), 503
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error='Expected JSON object'), 400
        try:
            return jsonify(ranker.rank(body))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except Exception:
            app.logger.exception('Reranker NPU inference failed')
            return jsonify(error='Reranker NPU inference failed'), 503

    return app


def main():
    host = os.environ.get('NPU_BIND', '127.0.0.1')
    if host not in ('127.0.0.1', '::1', 'localhost'):
        raise RuntimeError('Из соображений приватности NPU server должен слушать только loopback')
    port = int(os.environ.get('NPU_PORT', '8765'))
    mode = os.environ.get('NPU_SERVICE', 'rerank')
    if mode not in ('rerank', 'embeddings', 'both'):
        raise RuntimeError('NPU_SERVICE должен быть rerank, embeddings или both')
    print(f'[startup] service={mode} port={port}', flush=True)
    manager = ModelManager()
    if mode in ('embeddings', 'both'):
        print(
            '[startup] loading BGE-M3 (tokenizer + ONNX session + warmup); HTTP starts after this', flush=True
        )
        instance = manager.load_embedding()
        print(
            f'[embeddings] backend={instance.backend} providers={instance.providers} '
            f'max_tokens={instance.max_tokens} max_batch={instance.max_batch}',
            flush=True,
        )
    reranker = start_session() if mode != 'embeddings' else ()
    print(f'[server] HTTP http://{host}:{port}/v1 (mode={mode})', flush=True)
    # HTTP concurrency feeds a single, memory-bounded cross-request embedding worker.
    serve(
        create_app(*reranker, manager=manager),
        host=host,
        port=port,
        threads=int(os.environ.get('HTTP_THREADS', '8')),
        connection_limit=128,
    )


if __name__ == '__main__':
    main()
