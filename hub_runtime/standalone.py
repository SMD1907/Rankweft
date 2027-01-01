"""Standalone HTTP server for BGE-M3 and reranking on AMD NPU."""

from __future__ import annotations

import os
import signal
import threading
from contextlib import contextmanager
from pathlib import Path

from flask import Flask, jsonify, request
from waitress import serve

from hub_runtime.reranking import MODEL_NAME, SEQ, VITIS, Reranker

from .api.access import command_body, local_admin
from .model_store import prepare_standalone_embedding, prepare_standalone_reranker
from .rank_validation import validate_rank_request
from .standalone_embeddings import MODEL as EMBEDDING_NAME
from .standalone_embeddings import BgeM3, register_embeddings
from .standalone_ranker import LazyReranker

_UNSET = object()


class ModelManager:
    """Only model lifetime and inference. No RAG, document ingestion or database."""

    def __init__(self, root=None, embedder=None, *, autoload=False, preparer=None):
        self.root = (
            Path(
                root
                or os.environ.get('NPU_EMBEDDING_DIR', str(Path(__file__).resolve().parents[1] / 'bge-m3'))
            )
            .expanduser()
            .resolve()
        )
        self.lock = threading.Condition(threading.RLock())
        self.cancelled = threading.Event()
        self.autoload = autoload
        self.preparer = preparer
        self.embedder = embedder
        self.active = 0
        self.switching = False

    def get_embedding(self):
        return self.embedder

    def load_embedding(self, backend=_UNSET):
        with self.lock:
            self.lock.wait_for(lambda: not self.switching or self.cancelled.is_set())
            if self.cancelled.is_set():
                raise RuntimeError('Standalone server is shutting down')
            # An empty load request keeps a live model or reuses the startup policy.
            if backend is _UNSET:
                if self.embedder is not None:
                    return self.embedder
                backend = os.environ.get('EMBEDDING_BACKEND', 'npu')
            if backend not in ('auto', 'cpu', 'npu'):
                raise ValueError('backend must be auto, cpu or npu')
            if self.embedder is not None and (backend == 'auto' or self.embedder.backend == backend):
                return self.embedder
            if backend == 'auto':
                graph = Path(
                    os.environ.get('EMBEDDING_NPU_GRAPH', str(self.root / 'bge-m3.onnx'))
                ).expanduser()
                backend = 'npu' if graph.is_file() else 'cpu'
            self.switching = True
            try:
                if self.preparer:
                    self.preparer(self.root, backend, self.cancelled)
                self.lock.wait_for(lambda: not self.active or self.cancelled.is_set())
                if self.cancelled.is_set():
                    raise RuntimeError('Standalone server is shutting down')
                # Prepare files before releasing a working model.
                old, self.embedder = self.embedder, None
                if old is not None:
                    old.close()
                self.embedder = BgeM3(self.root, backend)
                return self.embedder
            finally:
                self.switching = False
                self.lock.notify_all()

    @contextmanager
    def use_embedding(self):
        with self.lock:
            self.lock.wait_for(lambda: not self.switching or self.cancelled.is_set())
            if self.cancelled.is_set():
                raise RuntimeError('Standalone server is shutting down')
            instance = self.embedder or (self.load_embedding() if self.autoload else None)
            if instance is None:
                raise RuntimeError('BGE-M3 embeddings are not loaded')
            self.active += 1
        try:
            yield instance
        finally:
            with self.lock:
                self.active -= 1
                self.lock.notify_all()

    def unload_embedding(self):
        with self.lock:
            self.lock.wait_for(lambda: not self.switching)
            self.switching = True
            try:
                self.lock.wait_for(lambda: not self.active)
                old, self.embedder = self.embedder, None
                if old is not None:
                    old.close()
                return old is not None
            finally:
                self.switching = False
                self.lock.notify_all()

    def close(self):
        self.cancelled.set()
        self.unload_embedding()


def create_app(
    tokenizer=None, session=None, inputs=(), providers=(), embedder=None, manager=None, rank_manager=None
):
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = int(os.environ.get('HTTP_MAX_BYTES', 32 * 1024 * 1024))
    if manager is None:
        manager = ModelManager(embedder=embedder)
    register_embeddings(app, manager)
    ranker = Reranker(tokenizer, session, inputs, providers)

    def current_ranker():
        return rank_manager.get() if rank_manager is not None else ranker if session is not None else None

    def admin_allowed():
        return local_admin(os.environ.get('MODEL_ADMIN_TOKEN'))

    @app.get('/v1/models')
    def models():
        instance = manager.get_embedding()
        current = current_ranker()
        return jsonify(
            object='list',
            data=[
                {
                    'id': MODEL_NAME,
                    'object': 'model',
                    'loaded': current is not None,
                    'backend': 'npu' if current is not None else None,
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
        current = current_ranker()
        return jsonify(
            id=model_id,
            object='model',
            loaded=(current is not None if model_id == MODEL_NAME else instance is not None),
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
        current = current_ranker()
        if current is None and instance is None:
            return jsonify(error='No loaded models'), 503
        active_providers = current.providers if current is not None else []
        assigned = current is not None and VITIS in active_providers
        return jsonify(
            status='ok',
            model=MODEL_NAME if current is not None else None,
            npu_assigned=assigned,
            providers=active_providers,
            seq_length=SEQ,
            batch_size=1,
            reranker={
                'loaded': current is not None,
                'model': MODEL_NAME,
                'npu_assigned': assigned,
                'providers': active_providers,
            },
            embeddings=instance.status() if instance else {'loaded': False},
        )

    @app.post('/v1/rerank')
    @app.post('/rerank')
    def rerank():
        if session is None and rank_manager is None:
            return jsonify(error='Reranker is disabled'), 503
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error='Expected JSON object'), 400
        try:
            _, documents, top_n = validate_rank_request(body)
            if not documents or top_n == 0:
                return jsonify(model=MODEL_NAME, results=[])
            if rank_manager is not None:
                with rank_manager.use() as current:
                    return jsonify(current.rank(body))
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
    auto_pull = os.getenv('RANKWEFT_AUTO_PULL') == '1'
    manager = ModelManager(
        autoload=mode in ('embeddings', 'both'),
        preparer=prepare_standalone_embedding if auto_pull else None,
    )
    ranker = (
        LazyReranker(preparer=prepare_standalone_reranker if auto_pull else None)
        if mode in ('rerank', 'both')
        else None
    )

    def stop(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    print(f'[server] HTTP http://{host}:{port}/v1 (mode={mode})', flush=True)
    try:
        serve(
            create_app(manager=manager, rank_manager=ranker),
            host=host,
            port=port,
            threads=int(os.environ.get('HTTP_THREADS', '8')),
            connection_limit=128,
        )
    finally:
        manager.close()
        if ranker is not None:
            ranker.close()


if __name__ == '__main__':
    main()
