"""Standalone HTTP adapter. Dynamic CPU graphs allow the full BGE-M3 context."""

import time

from flask import jsonify, request

from .api.embeddings import encoding_format, openai_response, serialize, valid_input
from .contracts import MODEL, Busy, InputTooLong
from .embedding_backends import _env_int
from .embeddings import MAX_TOKENS
from .embeddings import BgeM3 as Encoder


class BgeM3(Encoder):
    default_tokens = MAX_TOKENS
    max_static_batch = 1


def register_embeddings(app, embedder):
    """embedder may be an instance or a no-argument provider (hot load/unload)."""
    get_model = embedder if callable(embedder) else lambda: embedder

    @app.get('/v1/embeddings/health')
    def embedding_health():
        instance = get_model()
        if instance is None:
            return jsonify(error='BGE-M3 embeddings are not loaded'), 503
        return jsonify(status='ok', **instance.status())

    @app.post('/v1/embeddings')
    @app.post('/embeddings')
    def embed():
        instance = get_model()
        if instance is None:
            return jsonify(error='BGE-M3 embeddings are not loaded'), 503
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error='Expected JSON object'), 400
        if body.get('model', MODEL) not in (MODEL, 'bge-m3'):
            return jsonify(error='Unsupported embedding model'), 400
        try:
            maximum = _env_int('EMBEDDING_MAX_REQUEST_INPUTS', 1024, 1, 8192)
            values = valid_input(body, maximum)
            encoding = encoding_format(body)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        started = time.perf_counter()
        try:
            vectors, token_count = instance.encode(values)
        except InputTooLong as exc:
            return jsonify(error=str(exc)), 400
        except Busy as exc:
            return jsonify(error=str(exc)), 429
        except Exception:
            app.logger.exception('BGE-M3 embedding inference failed')
            return jsonify(error='Embedding inference failed'), 503
        app.logger.info(
            'embeddings batch=%s elapsed=%.1f ms backend=%s',
            len(values),
            (time.perf_counter() - started) * 1000,
            instance.backend,
        )
        return openai_response(serialize(vectors, encoding), token_count)
