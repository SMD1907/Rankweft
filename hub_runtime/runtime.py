"""Composition root and model operations shared by the Hub's HTTP adapters."""

import os
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial

from .catalog import Registry, idle_settings, load_settings, validate_settings
from .embedding_manager import EmbeddingHub
from .flm import FlmHub
from .http_backend import UpstreamError
from .manager import HubBusy
from .model_store import model_roots, prepare_embedding, prepare_flm, prepare_reranker
from .paddle import PADDLE_MODEL, PaddleHub
from .rank_manager import RANK_MODEL, SYSTEMD_MODEL, RerankHub, SystemdRerankHub
from .rank_validation import validate_rank_request
from .remote_embeddings import RemoteEmbeddings
from .routing import EmbeddingRouter


@dataclass
class Hub:
    registry: Registry
    embeddings: EmbeddingRouter
    default_rank: str

    def close(self):
        with ExitStack() as cleanup:
            for owner in self.registry.owners.values():
                cleanup.callback(owner.close)
            if self.embeddings.remote:
                cleanup.callback(self.embeddings.remote.close)

    def listed(self):
        remote = self.embeddings.remote
        items = self.registry.listed()
        if remote:
            route = remote.snapshot()
            for item in items:
                if item['name'] == remote.profile:
                    item['remote_state'] = route['state']
                    item['local_available'] = item['available']
                    if route['health']:
                        item.update(
                            available=True,
                            loaded=True,
                            location='remote',
                            active_backend=route['health'].get('backend'),
                        )
        return items

    def states(self):
        return {
            name: owner.status()
            for name, owner in self.registry.owners.items()
            if owner is not self.embeddings.local
        }

    def rank_health(self, current):
        local_rank = current.get('reranker', {})
        external_rank = current.get('reranker_systemd', {})
        if self.default_rank == SYSTEMD_MODEL or (
            not local_rank.get('loaded') and external_rank.get('loaded')
        ):
            details = self.registry.owner(SYSTEMD_MODEL).check_service()
            return {
                **details,
                'model': details.get('model'),
                'loaded': bool(details.get('npu_assigned')),
                'npu_assigned': details.get('npu_assigned', False),
                'providers': details.get('providers', []),
                'state': 'ready' if details.get('npu_assigned') else 'unavailable',
            }
        details = local_rank.get('model_status', {})
        return {
            **details,
            'model': details.get('model'),
            'loaded': bool(local_rank.get('loaded')),
            'npu_assigned': details.get('npu_assigned', False),
            'providers': details.get('providers', []),
            'state': local_rank.get('state', 'idle'),
            'last_error': local_rank.get('last_error'),
        }

    def rerank(self, body):
        requested = body.get('model')
        if requested not in (None, RANK_MODEL, SYSTEMD_MODEL):
            raise ValueError('Unsupported model')
        name = SYSTEMD_MODEL if requested == SYSTEMD_MODEL else self.default_rank
        owner = self.registry.owner(name)
        if owner is None:
            raise UpstreamError(404, 'Reranker is disabled')
        if name == RANK_MODEL:
            _, documents, top_n = validate_rank_request({**body, 'model': RANK_MODEL})
            if not documents or top_n == 0:
                return {'model': RANK_MODEL, 'results': []}
        try:
            with owner.use(name, autoload=True) as engine:
                return engine.rank({**body, 'model': RANK_MODEL})
        except UpstreamError as exc:
            if exc.status >= 500 or exc.status == 404:
                try:
                    owner.schedule(name, unload=True)
                except (HubBusy, KeyError):
                    pass
            raise


def create_hub(
    config,
    *,
    manager=None,
    flm_manager=None,
    rerank_manager=None,
    remote=None,
    default_embedding=None,
    embeddings_only=False,
):
    model_settings = validate_settings(config['models']) if 'models' in config else load_settings()
    idle = idle_settings(model_settings)
    remote_options = config.get('remote_embeddings', {})
    embedding_options = config.get('embeddings', {})
    rank_options = config.get('reranker', {})
    wants_remote = not embeddings_only and bool(
        remote_options.get('url', os.getenv('MODEL_HUB_REMOTE_EMBED_URL'))
    )
    default_idle = 1800 if embeddings_only else 300
    if wants_remote:
        default_idle = remote_options.get('local_idle_seconds', default_idle)
    embedding_prepare = rank_prepare = None
    if os.getenv('RANKWEFT_AUTO_PULL') == '1':
        embedding_root, rank_root = model_roots(config)
        embedding_prepare = partial(prepare_embedding, embedding_root)
        rank_prepare = partial(prepare_reranker, rank_root)
    hub = manager or EmbeddingHub(
        root=embedding_options.get('model_dir'),
        backend='cuda' if embeddings_only else 'npu',
        engine_settings=embedding_options,
        idle_seconds=embedding_options.get('idle_seconds', default_idle),
        idle_overrides=idle,
        preparer=embedding_prepare,
    )
    rank_url = rank_options.get('url', os.getenv('MODEL_HUB_RERANK_URL'))
    default_rank = SYSTEMD_MODEL if not embeddings_only and rank_url else RANK_MODEL
    registry = Registry()
    registry.add('embedding', hub)
    if not embeddings_only:
        registry.add(
            'reranker',
            rerank_manager
            or RerankHub(
                root=rank_options.get('model_dir'),
                idle_seconds=300,
                idle_overrides=idle,
                preparer=rank_prepare,
            ),
        )
        registry.add('reranker_systemd', SystemdRerankHub(url=rank_url, idle_overrides=idle))
        registry.add(
            'flm',
            flm_manager
            or FlmHub(
                idle_seconds=config.get('flm', {}).get('idle_seconds'),
                idle_overrides=idle,
                settings=model_settings,
                preparer=prepare_flm if os.getenv('RANKWEFT_AUTO_PULL') == '1' else None,
            ),
        )
        paddle = config.get('paddle', {})
        if paddle.get('enabled', False):
            registry.add('paddle', PaddleHub(paddle, model_settings.get(PADDLE_MODEL), idle_overrides=idle))
    registered = registry.catalog()
    for name in model_settings:
        if name not in registered:
            raise ValueError(f'Unknown model in MODEL_HUB_CONFIG: {name}')
        if 'startup_timeout' in model_settings[name] and registered[name].engine not in ('flm', 'vllm'):
            raise ValueError(f'{name}: startup_timeout applies to generation-server readiness')
    if remote is None and wants_remote:
        remote = RemoteEmbeddings.from_settings(hub, remote_options)
    routing = EmbeddingRouter(hub, remote, default_embedding, embeddings_only)
    return Hub(registry, routing, default_rank)
