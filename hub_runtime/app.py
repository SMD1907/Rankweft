"""Rankweft HTTP entry point for embeddings, reranking and generation."""

import argparse
import os
import signal
from pathlib import Path

from flask import Flask, jsonify
from waitress import create_server

from .api import embeddings, generation, management, reranking
from .api.access import authorized, local_admin
from .configuration import load_config
from .runtime import create_hub


def build_app(
    manager=None,
    flm_manager=None,
    rerank_manager=None,
    *,
    remote=None,
    default_embedding=None,
    embeddings_only=False,
    api_token=None,
    config=None,
):
    config = config or {}
    server = config.get('server', {})
    hub = create_hub(
        config,
        manager=manager,
        flm_manager=flm_manager,
        rerank_manager=rerank_manager,
        remote=remote,
        default_embedding=default_embedding,
        embeddings_only=embeddings_only,
    )
    app = Flask(__name__)
    app.extensions.update(hub=hub, model_registry=hub.registry, remote_embeddings=hub.embeddings.remote)
    app.config['MAX_CONTENT_LENGTH'] = int(
        server.get('max_http_bytes', os.getenv('MODEL_HUB_MAX_HTTP_BYTES', str(32 * 1024 * 1024)))
    )
    admin_token = server.get('admin_token', os.getenv('MODEL_HUB_ADMIN_TOKEN'))

    @app.before_request
    def authenticate():
        if not authorized(api_token):
            return jsonify(error='Valid API token required'), 401

    def admin_ok():
        return local_admin(admin_token)

    management.register(app, hub, admin_ok)
    embeddings.register(app, hub.embeddings)
    reranking.register(app, hub, admin_ok)
    generation.register(app, hub.registry)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='JSON settings file (default: model-hub.json)')
    parser.add_argument('--port', type=int)
    parser.add_argument('--preload', action='append', help=argparse.SUPPRESS)
    parser.add_argument('--threads', type=int)
    parser.add_argument('--embedding-backend', choices=('npu', 'cuda'))
    parser.add_argument('--host')
    parser.add_argument('--auto-preload', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        server = config.get('server', {})
        host = args.host or server.get('host', '127.0.0.1')
        port = (
            args.port
            if args.port is not None
            else int(server.get('port', os.getenv('MODEL_HUB_PORT', '8767')))
        )
        threads = args.threads if args.threads is not None else server.get('threads', 8)
        cuda = (args.embedding_backend or config.get('embeddings', {}).get('backend', 'npu')) == 'cuda'
        token = server.get('api_token', os.getenv('MODEL_HUB_API_TOKEN'))
        if not 1 <= port <= 65535 or not 1 <= threads <= 64:
            raise ValueError('server.port must be 1..65535 and server.threads must be 1..64')
        if host not in ('127.0.0.1', '::1', 'localhost') and not (cuda and token):
            raise ValueError('LAN serving requires embeddings.backend=cuda and server.api_token')

        if args.preload or args.auto_preload or server.get('preload') or os.getenv('MODEL_HUB_PRELOAD'):
            print('[hub] Startup preload is disabled; models load on demand', flush=True)
        app = build_app(
            default_embedding='bge-m3:cls1024' if cuda else None,
            embeddings_only=cuda,
            api_token=token if cuda else None,
            config=config,
        )
    except ValueError as exc:
        parser.error(str(exc))
    hub = app.extensions['hub']
    try:
        listener = create_server(app, host=host, port=port, threads=threads, connection_limit=128)
    except OSError as exc:
        hub.close()
        parser.error(f'Cannot bind {host}:{port}: {exc}')

    def stop(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    try:
        print(f'[hub] API listening on http://{host}:{port}', flush=True)
        listener.run()
    finally:
        try:
            listener.close()
        finally:
            hub.close()


if __name__ == '__main__':
    main()
