"""Model discovery, snapshots and asynchronous lifecycle commands."""

from flask import jsonify, request

from ..manager import HubBusy
from ..runtime import Hub
from .access import command_body


def register(app, hub: Hub, admin_ok):
    registry = hub.registry

    @app.get('/health')
    @app.get('/healthz')
    def health():
        current = hub.states()
        rank = hub.rank_health(current)
        return jsonify(
            status='ok',
            **hub.embeddings.status(),
            flm=current.get('flm'),
            reranker=rank,
            model=rank['model'],
            npu_assigned=rank['npu_assigned'],
            providers=rank['providers'],
        )

    @app.get('/api/version')
    def version():
        return jsonify(version='ragctl-model-hub/1.0', type='embedding-reranking-and-flm', product='Rankweft')

    @app.get('/api/tags')
    def tags():
        return jsonify(models=hub.listed())

    @app.get('/v1/models')
    def openai_models():
        return jsonify(
            object='list',
            data=[
                {
                    'id': item['name'],
                    'object': 'model',
                    'loaded': item['loaded'],
                    'available': item['available'],
                    'backend': item['backend'],
                    'kind': item['kind'],
                    'remote_state': item.get('remote_state'),
                    'location': item.get('location'),
                    'active_backend': item.get('active_backend'),
                }
                for item in hub.listed()
            ],
        )

    @app.get('/api/ps')
    @app.get('/api/status')
    def ps():
        state = hub.embeddings.status()
        current = hub.states()
        models = [
            {'name': model['loaded'], **(model.get('model_status') or {})}
            for model in (state, *current.values())
            if model['loaded']
        ]
        route = state.get('embedding_route')
        if route and route['health']:
            models.append({**route['health'], 'name': route['model'], 'location': 'remote'})
        return jsonify(models=models, **state, **current)

    @app.route('/api/show', methods=['GET', 'POST'])
    def show():
        params = request.get_json(silent=True) if request.method == 'POST' else request.args
        if params is not None and not hasattr(params, 'get'):
            return jsonify(error='Expected a JSON object'), 400
        name = (params or {}).get('model') or (params or {}).get('name')
        item = next((item for item in hub.listed() if item['name'] == name), None)
        if item is None:
            return jsonify(error='Unknown model', models=list(registry.catalog())), 404
        owner = registry.owner(name)
        state = owner.status()
        info = state.get('model_status') if state['loaded'] == name else None
        remote = hub.embeddings.remote
        if remote and item.get('location') == 'remote':
            info = remote.snapshot()['health']
        return jsonify(
            **item,
            idle_seconds=owner.idle_seconds(name),
            runtime=info,
            last_error=state['last_error'] if state.get('error_model') == name else None,
        )

    @app.get('/api/jobs/<job_id>')
    def job(job_id):
        owner, entry = registry.job(job_id)
        if entry is None:
            return jsonify(error='Unknown job'), 404
        entry['elapsed_seconds'] = owner.job_elapsed(entry)
        return jsonify(**entry, active_requests=owner.status()['active_requests'])

    def manage(unload=False):
        if not admin_ok():
            return jsonify(error='Localhost and admin token required'), 403
        body = command_body()
        if body is None:
            return jsonify(error='Expected JSON object'), 400
        name = body.get('model', body.get('name'))
        if (not unload or 'model' in body or 'name' in body) and (
            not isinstance(name, str) or not name.strip()
        ):
            return jsonify(error='model string required'), 400
        owner = registry.owner(name) if name else hub.embeddings.local
        if owner is None:
            return jsonify(error=f'Unknown model {name}. GET /api/tags to list models'), 404
        if body.get('wait') is True:
            try:
                timeout = max(1.0, min(float(body.get('timeout', 900)), 3600.0))
            except (TypeError, ValueError):
                return jsonify(error='timeout must be a number'), 400
        try:
            job = owner.schedule(name, unload=unload)
        except KeyError as exc:
            return jsonify(error=str(exc)), 404
        except (FileNotFoundError, ValueError) as exc:
            return jsonify(error=str(exc)), 400
        except HubBusy as exc:
            return jsonify(error=str(exc)), 409
        if body.get('wait') is True and job['job_id']:
            data = owner.wait_job(job['job_id'], timeout)
            if data is not None:
                return jsonify(**data), (503 if data['state'] == 'failed' else 200)
        return jsonify(**job, progress_url=(f'/api/jobs/{job["job_id"]}' if job['job_id'] else None)), (
            202 if job['job_id'] else 200
        )

    @app.post('/api/load')
    def load():
        return manage()

    @app.post('/api/unload')
    def unload():
        return manage(unload=True)
