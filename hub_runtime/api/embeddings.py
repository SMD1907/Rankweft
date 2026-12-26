"""OpenAI-style and Ollama-style embedding requests and tokenizer probes."""

import base64
import time

from flask import jsonify, request

from ..contracts import DIMENSIONS, MODEL, Busy
from ..manager import HubBusy
from ..routing import EmbeddingRouter


def valid_input(body, maximum=1024):
    texts = body.get('input')
    if isinstance(texts, str):
        texts = [texts]
    if (
        not isinstance(texts, list)
        or not 1 <= len(texts) <= maximum
        or not all(isinstance(t, str) and 0 < len(t) <= 200000 for t in texts)
    ):
        raise ValueError(f'input must be 1..{maximum} nonempty strings (<=200000 characters each)')
    if body.get('dimensions', DIMENSIONS) != DIMENSIONS:
        raise ValueError(f'Only {DIMENSIONS} dimensions are supported')
    return texts


def encoding_format(body):
    encoding = body.get('encoding_format', 'float')
    if encoding not in ('float', 'base64'):
        raise ValueError('encoding_format must be float or base64')
    return encoding


def serialize(vectors, encoding):
    if encoding == 'float':
        return [v.tolist() for v in vectors]
    return [base64.b64encode(v.astype('<f4', copy=False).tobytes()).decode('ascii') for v in vectors]


def openai_response(data, used, **extras):
    return jsonify(
        object='list',
        model=MODEL,
        data=[{'object': 'embedding', 'index': i, 'embedding': v} for i, v in enumerate(data)],
        usage={'prompt_tokens': used, 'total_tokens': used},
        **extras,
    )


def register(app, router: EmbeddingRouter):
    @app.get('/v1/embeddings/health')
    def embedding_health():
        return router.health(request.args.get('model'), accept_cold=request.args.get('accept_cold') == '1')

    def embed_implementation(ollama=False):
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error='Expected JSON object'), 400
        try:
            texts = valid_input(body)
            actual = router.resolve(body.get('model'))
            encoding = encoding_format(body)
            started = time.monotonic()
            (vectors, used), location = router.run(actual, texts)
            data = serialize(vectors, encoding)
        except HubBusy as exc:
            return jsonify(error=str(exc)), 503
        except Busy as exc:
            return jsonify(error=str(exc)), 429
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except Exception:
            app.logger.exception('Embedding failure')
            return jsonify(error='Embedding inference failed; check server logs'), 503
        elapsed_ns = int((time.monotonic() - started) * 1e9)
        if ollama:
            response = jsonify(
                model=actual, embeddings=data, prompt_eval_count=used, total_duration=elapsed_ns
            )
        else:
            response = openai_response(data, used, variant=actual)
        response.headers['X-Embedding-Location'] = location
        return response

    @app.post('/api/tokenize')
    def tokenize_counts():
        """Return exact BGE-M3 token counts (including BOS/EOS), no inference.

        Intended for checking 512/1024 context boundaries and constructing
        exact-length benchmarks; does not expose private token IDs.
        """
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error='Expected JSON object'), 400
        try:
            texts = valid_input(body)
            if len(texts) > 16:
                raise ValueError('Tokenizer probe accepts at most 16 texts')
            (counts, maximum), _ = router.run(router.resolve(body.get('model')), texts, tokenize=True)
            return jsonify(
                token_counts=counts,
                max_tokens=maximum,
                fits=[2 <= n <= maximum for n in counts],
                includes_special_tokens=True,
                truncation=False,
            )
        except HubBusy as exc:
            return jsonify(error=str(exc)), 503
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

    @app.post('/api/embed')
    def ollama_embed():
        return embed_implementation(ollama=True)

    @app.post('/v1/embeddings')
    def openai_embed():
        return embed_implementation()
