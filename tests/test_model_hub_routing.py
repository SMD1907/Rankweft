import threading
import time

import numpy as np
import pytest
from test_manager import wait_job

from hub_runtime.app import build_app
from hub_runtime.embedding_manager import EmbeddingHub
from hub_runtime.http_backend import UpstreamError
from hub_runtime.rank_manager import RANK_MODEL, SYSTEMD_MODEL, RerankHub
from hub_runtime.remote_embeddings import CONTRACT, RemoteEmbeddings

PROFILE = 'bge-m3:cls1024'
VECTOR = np.full(1024, 1 / 32, dtype=np.float32)


class EmbedEngine:
    def __init__(self, spec):
        self.spec = spec
        self.max_tokens = spec.seq

    def status(self):
        return {'backend': self.spec.backend, 'providers': ['fake']}

    def encode(self, texts):
        return [VECTOR for _ in texts], 3 * len(texts)

    def tokenizer(self, texts, **kwargs):
        return {'input_ids': [[0, 42, 2] for _ in texts]}

    def close(self, wait=True):
        pass


def embedding(root, backend='npu', **kwargs):
    graphs = root / 'onnx'
    graphs.mkdir(parents=True)
    for name in ('bge-m3-b1-s512.onnx', 'bge-m3-b1-s1024.onnx', 'bge-m3-cls-dynamic.onnx', 'model.onnx_data'):
        (graphs / name).touch()
    return EmbeddingHub(root, factory=EmbedEngine, backend=backend, **kwargs)


class AppEndpoint:
    def __init__(self, app):
        self.app = app
        self.health_calls = 0
        self.embedding_calls = 0
        self.online = True
        self.wrong_contract = False
        self.inference_failure = None

    def json(self, path, body=None, **kwargs):
        health = path.split('?', 1)[0] == '/v1/embeddings/health'
        if health:
            self.health_calls += 1
        else:
            self.embedding_calls += 1
        if not self.online:
            raise UpstreamError(503, 'PC offline')
        if not health and self.inference_failure:
            raise self.inference_failure
        response = self.app.test_client().open(
            path,
            method='GET' if body is None else 'POST',
            json=body,
            headers={'Authorization': 'Bearer testing'},
        )
        if response.status_code != 200:
            raise UpstreamError(response.status_code, response.json['error'])
        if health and self.wrong_contract:
            return {**response.json, 'contract': 'unrelated'}
        return response.json


def until(predicate, timeout=2):
    stop = time.monotonic() + timeout
    while time.monotonic() < stop:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError('condition did not become true')


@pytest.fixture
def setup_hubs(tmp_path):
    pc = embedding(tmp_path / 'pc', 'cuda')
    assert wait_job(pc, pc.schedule(PROFILE))['state'] == 'ready'
    pc_app = build_app(pc, embeddings_only=True, api_token='testing')
    local = embedding(tmp_path / 'local')
    try:
        yield pc_app, local, AppEndpoint(pc_app)
    finally:
        local.close()
        pc.close()


def embed(client, path='/v1/embeddings', model=PROFILE):
    return client.post(path, json={'model': model, 'input': ['текст', 'формула']})


def test_matching_pc_serves_both_apis_without_loading_local(setup_hubs):
    pc_app, local, endpoint = setup_hubs
    route = RemoteEmbeddings(local, endpoint, PROFILE, probe_seconds=60)
    client = build_app(local, remote=route).test_client()
    try:
        first = embed(client)
        assert first.status_code == 200 and first.headers['X-Embedding-Location'] == 'remote'
        assert first.json['variant'] == PROFILE and first.json['data'][0]['embedding'] == VECTOR.tolist()
        assert embed(client, '/api/embed', model='BAAI/bge-m3').json['embeddings'][1] == VECTOR.tolist()
        tokenization = client.post('/api/tokenize', json={'model': PROFILE, 'input': 'текст'})
        assert tokenization.json['token_counts'] == [3]
        health = client.get('/v1/embeddings/health').json
        assert (health['location'], health['contract'], health['max_tokens']) == ('remote', CONTRACT, 1024)
        assert client.get('/api/ps').json['embedding_route']['state'] == 'remote_ready'
        assert local.status()['jobs'] == []
        assert endpoint.health_calls == 1 and endpoint.embedding_calls == 3
        assert pc_app.test_client().get('/v1/embeddings/health').status_code == 401
    finally:
        route.close()


@pytest.mark.parametrize('bad_status', [503, 429])
def test_pc_failure_falls_back_and_uses_local_until_unload(setup_hubs, bad_status):
    _, local, endpoint = setup_hubs
    route = RemoteEmbeddings(local, endpoint, PROFILE, probe_seconds=0.03)
    client = build_app(local, remote=route).test_client()
    try:
        assert embed(client).headers['X-Embedding-Location'] == 'remote'
        endpoint.inference_failure = UpstreamError(bad_status, 'PC not serving embeddings')
        assert embed(client).headers['X-Embedding-Location'] == 'local'
        count = endpoint.health_calls
        endpoint.inference_failure = None
        time.sleep(0.1)
        assert embed(client).headers['X-Embedding-Location'] == 'local'
        assert endpoint.health_calls == count
        assert client.get('/api/status').json['loaded'] == PROFILE
        assert client.post('/api/unload', json={'model': PROFILE, 'wait': True}).status_code == 200
        until(lambda: route.snapshot()['state'] == 'remote_ready')
        assert embed(client).headers['X-Embedding-Location'] == 'remote'
    finally:
        route.close()


@pytest.mark.parametrize('scenario', ['offline', 'wrong-ssid', 'wrong-contract'])
def test_unavailable_pc_starts_local_directly(setup_hubs, scenario):
    _, local, endpoint = setup_hubs
    endpoint.online = scenario != 'offline'
    endpoint.wrong_contract = scenario == 'wrong-contract'
    route = RemoteEmbeddings(
        local,
        endpoint,
        PROFILE,
        ssid='Home',
        network=lambda: {'Elsewhere' if scenario == 'wrong-ssid' else 'Home'},
    )
    client = build_app(local, remote=route).test_client()
    try:
        response = embed(client)
        assert response.status_code == 200 and response.headers['X-Embedding-Location'] == 'local'
        assert endpoint.embedding_calls == 0
        assert endpoint.health_calls == (0 if scenario == 'wrong-ssid' else 1)
    finally:
        route.close()


def test_remote_validation_error_does_not_start_local(setup_hubs):
    _, local, endpoint = setup_hubs
    endpoint.inference_failure = UpstreamError(400, 'too many tokens')
    route = RemoteEmbeddings(local, endpoint, PROFILE)
    try:
        response = embed(build_app(local, remote=route).test_client())
        assert response.status_code == 400
        assert response.json['error'] == 'too many tokens'
        assert local.status()['jobs'] == []
        assert route.snapshot()['state'] == 'remote_ready'
    finally:
        route.close()


def test_concurrent_fallback_shares_local_load(setup_hubs):
    _, local, endpoint = setup_hubs
    endpoint.online = False
    route = RemoteEmbeddings(local, endpoint, PROFILE)
    app = build_app(local, remote=route)
    try:
        gate = threading.Barrier(3)
        responses = []

        def request():
            gate.wait(timeout=2)
            responses.append(embed(app.test_client()))

        workers = [threading.Thread(target=request) for _ in range(2)]
        for worker in workers:
            worker.start()
        gate.wait(timeout=2)
        for worker in workers:
            worker.join(timeout=3)
        assert len(responses) == 2 and all(r.status_code == 200 for r in responses)
        assert len(local.status()['jobs']) == 1
    finally:
        route.close()


class FakeRanker:
    def __init__(self, spec):
        self.spec = spec

    def rank(self, payload):
        assert payload['model'] == RANK_MODEL
        return {'model': RANK_MODEL, 'results': [{'index': 0, 'relevance_score': 0.75}]}

    def status(self):
        return {'model': self.spec.name, 'npu_assigned': True, 'providers': ['VitisAIExecutionProvider']}

    def close(self, wait=True):
        pass


def test_rerank_uses_shared_lifecycle_and_legacy_health_contract(tmp_path, monkeypatch):
    monkeypatch.delenv('MODEL_HUB_RERANK_URL', raising=False)
    (tmp_path / 'onnx').mkdir()
    (tmp_path / 'onnx/model_static128.onnx').touch()
    ranker = RerankHub(tmp_path, factory=FakeRanker)
    client = build_app(rerank_manager=ranker).test_client()
    try:
        assert client.get('/v1/rerank/health').status_code == 503
        response = client.post('/v1/rerank', json={'query': 'NPU?', 'documents': ['Ускоритель']})
        assert response.status_code == 200 and response.json['model'] == RANK_MODEL
        health = client.get('/health').json
        assert health['model'] == RANK_MODEL and health['npu_assigned']
        show = client.get('/api/show', query_string={'model': RANK_MODEL}).json
        assert show['kind'] == 'reranker' and show['loaded']
        job_id = client.get('/api/ps').json['reranker']['jobs'][0]['id']
        assert client.get(f'/api/jobs/{job_id}').json['state'] == 'ready'
        assert client.post('/api/unload', json={'model': RANK_MODEL, 'wait': True}).status_code == 200
        assert client.get('/v1/rerank/health').status_code == 503
    finally:
        ranker.close()


def test_systemd_adapter_reuses_service_with_same_api(monkeypatch):
    monkeypatch.setenv('MODEL_HUB_RERANK_URL', 'http://127.0.0.1:8765/v1/rerank')
    calls = []

    def request(endpoint, path, body=None, **kwargs):
        calls.append((path, body))
        if path == '/health':
            return {
                'status': 'ok',
                'model': RANK_MODEL,
                'npu_assigned': True,
                'providers': ['VitisAIExecutionProvider'],
            }
        return {'model': RANK_MODEL, 'results': []}

    monkeypatch.setattr('hub_runtime.rank_manager.Endpoint.json', request)
    app = build_app()
    client = app.test_client()
    try:
        assert client.post('/api/load', json={'model': SYSTEMD_MODEL, 'wait': True}).status_code == 200
        assert client.post('/v1/rerank', json={'model': RANK_MODEL, 'top_n': 0}).status_code == 200
        assert calls == [('/health', None), ('/v1/rerank', {'model': RANK_MODEL, 'top_n': 0})]
        assert client.get('/health').json['npu_assigned']
        assert client.get('/v1/rerank/health').status_code == 200
    finally:
        app.extensions['model_registry'].owner(SYSTEMD_MODEL).close()


def test_local_idle_timeout_resumes_background_probe(setup_hubs):
    _, local, endpoint = setup_hubs
    local._idle_overrides[PROFILE] = 0.05
    endpoint.online = False
    route = RemoteEmbeddings(local, endpoint, PROFILE, probe_seconds=0.025)
    client = build_app(local, remote=route).test_client()
    try:
        assert embed(client).headers['X-Embedding-Location'] == 'local'
        endpoint.online = True
        until(lambda: route.snapshot()['state'] == 'remote_ready')
        assert embed(client).headers['X-Embedding-Location'] == 'remote'
    finally:
        route.close()


def test_extra_flm_model_can_register_from_configuration(tmp_path, monkeypatch):
    config = tmp_path / 'models.json'
    config.write_text('{"custom-ocr:1": {"engine": "flm", "idle_seconds": 42, "startup_timeout": 12}}')
    monkeypatch.setenv('MODEL_HUB_CONFIG', str(config))
    monkeypatch.setattr('hub_runtime.flm.shutil.which', lambda _: '/usr/bin/flm')
    client = build_app().test_client()
    spec = client.get('/api/show', query_string={'model': 'custom-ocr:1'}).json
    assert (spec['engine'], spec['idle_seconds'], spec['startup_timeout']) == ('flm', 42, 12)
    assert spec['available']


def test_managed_startup_error_is_visible_in_job_status_and_catalog(tmp_path):
    (tmp_path / 'onnx').mkdir()
    (tmp_path / 'onnx/model_static128.onnx').touch()

    def fail(spec):
        raise RuntimeError('warmup reported no NPU work')

    ranker = RerankHub(tmp_path, factory=fail)
    client = build_app(rerank_manager=ranker).test_client()
    try:
        job = client.post('/api/load', json={'model': RANK_MODEL, 'wait': True})
        assert job.status_code == 503
        assert 'no NPU work' in job.json['error']
        assert client.get('/api/jobs/' + job.json['id']).json['state'] == 'failed'
        assert 'no NPU work' in client.get('/api/show', query_string={'model': RANK_MODEL}).json['last_error']
    finally:
        ranker.close()


def test_remote_cuda_advertises_cold_profile_and_loads_it_only_on_inference(tmp_path):
    pc = embedding(tmp_path / 'pc', 'cuda')
    local = embedding(tmp_path / 'local')
    pc_app = build_app(pc, embeddings_only=True, api_token='testing')
    endpoint = AppEndpoint(pc_app)
    route = RemoteEmbeddings(local, endpoint, PROFILE, probe_seconds=60)
    client = build_app(local, remote=route).test_client()
    try:
        until(lambda: route.snapshot()['state'] == 'remote_ready')
        health = route.snapshot()['health']
        assert health['state'] == 'idle' and health['providers'] == []
        assert client.get('/v1/embeddings/health').json['state'] == 'idle'
        assert pc.status()['jobs'] == []
        assert embed(client).headers['X-Embedding-Location'] == 'remote'
        assert pc.status()['loaded'] == PROFILE
        assert local.status()['jobs'] == []
    finally:
        route.close()
        local.close()
        pc.close()


def test_windows_embedding_holds_model_for_half_hour_of_inactivity(tmp_path, monkeypatch):
    from unittest.mock import Mock

    root = tmp_path / 'bge-m3'
    graph_dir = root / 'onnx'
    graph_dir.mkdir(parents=True)
    (graph_dir / 'bge-m3-cls-dynamic.onnx').touch()
    (graph_dir / 'model.onnx_data').touch()
    monkeypatch.setattr(EmbeddingHub, '_build', lambda self, spec: EmbedEngine(spec))
    clock = Mock()
    monkeypatch.setattr('hub_runtime.manager.threading.Timer', clock)
    app = build_app(embeddings_only=True, config={'embeddings': {'model_dir': str(root)}})
    hub = app.extensions['model_registry'].owners['embedding']
    client = app.test_client()
    try:
        cold = client.get('/v1/embeddings/health?accept_cold=1&model=bge-m3:cls1024')
        assert cold.json['state'] == 'idle'
        assert hub.status()['jobs'] == []
        clock.assert_not_called()
        assert embed(client).status_code == 200
        assert hub.status()['loaded'] == PROFILE
        assert clock.call_args.args[0] == 1800
        assert embed(client).status_code == 200
        seconds, expire = clock.call_args.args
        assert seconds == 1800
        expire(*clock.call_args.kwargs['args'])
        until(lambda: hub.status()['state'] == 'idle')
        assert hub.status()['loaded'] is None
    finally:
        hub.close()


def test_malformed_unload_must_not_release_a_loaded_model(tmp_path):
    local = embedding(tmp_path)
    try:
        client = build_app(local).test_client()
        assert embed(client).status_code == 200
        for data in ('{', 'null', '[]'):
            response = client.post('/api/unload', data=data, content_type='application/json')
            assert response.status_code == 400
            assert local.status()['loaded'] == PROFILE
            assert len(local.status()['jobs']) == 1
        assert client.post('/api/unload', json={'wait': True}).status_code == 200
    finally:
        local.close()


def test_hub_does_not_import_inference_libraries_when_idle():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            '-c',
            """
import sys
from hub_runtime.app import build_app
app = build_app(config={'models': {}, 'remote_embeddings': {'url': None}})
assert app.test_client().get('/api/status').status_code == 200
assert not {'onnxruntime', 'transformers', 'torch'} & sys.modules.keys()
""",
        ],
        check=True,
    )
