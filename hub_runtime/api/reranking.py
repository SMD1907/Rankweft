"""Reranking endpoints for the managed and standalone NPU adapters."""

from flask import jsonify, request

from ..http_backend import UpstreamError
from ..manager import HubBusy
from ..runtime import Hub


def register(app, hub: Hub, admin_ok):
    @app.post('/api/rerank')
    @app.post('/v1/rerank')
    def rerank():
        if not admin_ok():
            return jsonify(error='Local caller required'), 403
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error='Expected JSON object'), 400
        try:
            return jsonify(hub.rerank(body))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except UpstreamError as exc:
            return jsonify(error=str(exc)), exc.status if 400 <= exc.status <= 599 else 503
        except (HubBusy, FileNotFoundError) as exc:
            return jsonify(error=str(exc)), 503
        except Exception:
            app.logger.exception('Reranker inference failed')
            return jsonify(error='Reranker inference failed; check server logs'), 503

    @app.get('/v1/rerank/health')
    def rerank_health():
        rank = hub.rank_health(hub.states())
        status = 'ok' if rank['loaded'] else 'unavailable'
        return jsonify({**rank, 'status': status}), (200 if rank['loaded'] else 503)
