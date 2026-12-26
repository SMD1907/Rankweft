"""Choose a BGE profile and keep token probes and inference on the same route."""

import logging
from dataclasses import dataclass

from .bulk import settings as bulk_settings
from .contracts import CONTRACT, DIMENSIONS, MODEL
from .embedding_manager import EmbeddingHub
from .http_backend import UpstreamError
from .manager import HubBusy
from .remote_embeddings import RemoteEmbeddings


@dataclass
class EmbeddingRouter:
    local: EmbeddingHub
    remote: RemoteEmbeddings | None
    default: str | None
    embeddings_only: bool

    def status(self):
        status = self.local.status()
        if self.remote:
            status['embedding_route'] = self.remote.snapshot()
        return status

    def resolve(self, requested):
        if requested in (None, '', 'bge-m3', MODEL):
            return (
                self.local.status()['loaded']
                or self.default
                or (self.remote.profile if self.remote else bulk_settings(self.local.root)['model'])
            )
        if not isinstance(requested, str) or requested not in self.local.catalog():
            raise ValueError(f'Unknown embedding model {requested!r}. GET /api/tags to list models')
        return requested

    def run(self, name, texts, *, tokenize=False):
        if self.remote and self.remote.use_remote(name):
            try:
                operation = self.remote.tokenize if tokenize else self.remote.encode
                return operation(texts), 'remote'
            except UpstreamError as exc:
                if exc.status in (400, 413, 422):
                    raise ValueError(str(exc)) from exc
                self.remote.fail(exc)
                logging.getLogger(__name__).warning('Remote embedding unavailable for %s: %s', name, exc)
        try:
            with self.local.use(name, autoload=True) as engine:
                if tokenize:
                    counts = [
                        len(row)
                        for row in engine.tokenizer(
                            texts, add_special_tokens=True, padding=False, truncation=False, verbose=False
                        )['input_ids']
                    ]
                    return (counts, engine.max_tokens), 'local'
                return engine.encode(texts), 'local'
        except FileNotFoundError as exc:
            if self.remote and name == self.remote.profile:
                route = self.remote.snapshot()
                raise HubBusy(
                    f'{exc}; remote embedding unavailable: {route["last_error"] or route["state"]}'
                ) from exc
            raise HubBusy(str(exc)) from exc

    def health(self, profile=None, *, accept_cold=False):
        status = self.status()
        route = status.get('embedding_route')
        if route and route['health']:
            return {**route['health'], 'location': 'remote'}, 200
        name = status['loaded']
        common = dict(
            status='ok',
            model=MODEL,
            dimensions=DIMENSIONS,
            contract=CONTRACT,
            state=status['state'],
            location='local',
        )
        if name is None:
            if self.embeddings_only and accept_cold:
                spec = self.local.catalog().get(profile or self.default)
                pending = status['jobs'][-1] if status['jobs'] else {}
                starting = (
                    status['state'] == 'loading'
                    and pending.get('operation') == 'load'
                    and spec is not None
                    and pending.get('model') == spec.name
                )
                if (
                    spec
                    and spec.available
                    and (starting or status['state'] == 'idle' and not status['last_error'])
                ):
                    options = self.local.engine_settings or {}
                    return dict(
                        common,
                        backend=spec.backend,
                        providers=[],
                        variant=spec.name,
                        precision=options.get('cuda_precision', 'fp32'),
                        max_tokens=spec.seq,
                    ), 200
            return dict(error='No loaded BGE-M3 model', **status), 503
        info = status.get('model_status', {})
        return dict(
            common,
            backend=info.get('backend'),
            providers=info.get('providers'),
            precision=info.get('precision'),
            variant=name,
            max_tokens=self.local.catalog()[name].seq,
            npu_assignment=info.get('npu_assignment'),
        ), 200
