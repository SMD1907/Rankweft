"""Reranker adapters for a local ONNX session and the standalone service."""

import os
from pathlib import Path
from urllib.parse import urlsplit

from .contracts import RANK_LENGTH, RANK_MODEL
from .http_backend import Endpoint, UpstreamError
from .manager import ModelManager, ModelSpec

SYSTEMD_MODEL = 'bge-reranker:systemd'
DEFAULT_URL = 'http://127.0.0.1:8765/v1/rerank'


class RerankHub(ModelManager):
    def __init__(self, root=None, factory=None, **kwargs):
        root = root or os.getenv('NPU_MODEL_DIR', Path(__file__).resolve().parents[1] / 'model')
        super().__init__(root=root, factory=factory, **kwargs)

    def catalog(self):
        graph = self.root / 'onnx/model_static128.onnx'
        return {
            RANK_MODEL: ModelSpec(
                RANK_MODEL, 'npu', 'onnx', str(graph), RANK_LENGTH, 1, graph.is_file(), kind='reranker'
            )
        }

    def _build(self, spec):
        from .reranking import Reranker, start_session

        return Reranker(*start_session(self.root, spec.graph))


def service_endpoint(url):
    target = urlsplit(url)
    if (
        target.scheme != 'http'
        or target.hostname not in ('127.0.0.1', 'localhost', '::1')
        or target.username
        or target.password
        or target.query
        or target.fragment
    ):
        raise ValueError('reranker.url must point to HTTP on localhost')
    return Endpoint(f'{target.scheme}://{target.netloc}'), target.path or '/v1/rerank'


def service_health(endpoint, timeout):
    data = endpoint.json('/health', timeout=timeout, max_bytes=65536)
    if data.get('model') != RANK_MODEL or data.get('npu_assigned') is not True:
        raise UpstreamError(503, 'Standalone reranker health does not confirm NPU assignment')
    return {**data, 'backend': 'npu', 'engine': 'systemd'}


class ExternalReranker:
    def __init__(self, spec):
        self.endpoint, self.path = service_endpoint(spec.graph)
        self.health = service_health(self.endpoint, timeout=2)

    def status(self):
        return self.health

    def rank(self, body):
        return self.endpoint.json(self.path, {**body, 'model': RANK_MODEL}, timeout=120)

    def close(self, wait=True):
        pass


class SystemdRerankHub(ModelManager):
    def __init__(self, url=None, **kwargs):
        super().__init__(factory=ExternalReranker, **kwargs)
        self.url = url or DEFAULT_URL
        service_endpoint(self.url)

    def catalog(self):
        return {
            SYSTEMD_MODEL: ModelSpec(
                SYSTEMD_MODEL,
                'npu',
                'systemd',
                self.url,
                RANK_LENGTH,
                1,
                True,
                external=True,
                kind='reranker',
            )
        }

    def check_service(self):
        try:
            endpoint, _ = service_endpoint(self.url)
            return service_health(endpoint, timeout=0.75)
        except (ValueError, UpstreamError) as exc:
            return {'last_error': str(exc)}
