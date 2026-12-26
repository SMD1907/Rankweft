"""Pass generation responses through without releasing a streaming lease early."""

import json
from contextlib import ExitStack
from http.client import HTTPException

from flask import jsonify, request

from ..catalog import Registry
from ..manager import HubBusy


def register(app, registry: Registry):
    @app.post('/api/generate')
    @app.post('/api/chat')
    @app.post('/v1/completions')
    @app.post('/v1/chat/completions')
    def generation_proxy():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get('model'), str):
            return jsonify(error='Expected a JSON object with a model string'), 400
        name = body['model']
        owner = registry.owner(name)
        if owner is None or owner.catalog()[name].kind != 'generation':
            return jsonify(
                error='Unknown generation model',
                models=[model.name for model in registry.catalog().values() if model.kind == 'generation'],
            ), 404
        if request.path not in owner.paths:
            return jsonify(error=f'{name} supports {", ".join(owner.paths)}'), 400
        # Hold the model lease until the upstream body is consumed or the client disconnects.
        with ExitStack() as stack:
            try:
                engine = stack.enter_context(owner.use(name, autoload=True))
                connection = engine.connect()
                stack.callback(connection.close)
                connection.request(
                    'POST',
                    request.path,
                    json.dumps(body).encode(),
                    headers={'Content-Type': 'application/json'},
                )
                upstream = stack.enter_context(connection.getresponse())
                headers = [
                    (key, value)
                    for key, value in upstream.getheaders()
                    if key.lower() in ('content-type', 'content-encoding', 'cache-control', 'retry-after')
                ]
                if body.get('stream', request.path.startswith('/api/')) and upstream.status < 400:
                    response = app.response_class(
                        iter(lambda: upstream.read1(65536), b''),
                        status=upstream.status,
                        headers=headers,
                        direct_passthrough=False,
                    )
                    response.call_on_close(stack.pop_all().close)
                    return response
                return app.response_class(upstream.read(), status=upstream.status, headers=headers)
            except (HubBusy, OSError, HTTPException) as exc:
                return jsonify(error=str(exc)), 503
