import threading
from pathlib import Path

import numpy as np

from hub_runtime.app import build_app
from hub_runtime.embedding_manager import EmbeddingHub
from hub_runtime.rank_manager import RANK_MODEL, RerankHub


class Engine:
    def __init__(self, spec):
        self.spec = spec
        self.closed = False

    def status(self):
        return {'model': self.spec.name, 'providers': ['fake'], 'npu_assigned': True}

    def encode(self, texts):
        return [np.full(1024, 1 / 32, dtype=np.float32) for _ in texts], len(texts)

    def rank(self, body):
        return {'model': RANK_MODEL, 'results': [{'index': 0, 'relevance_score': 0.5}]}

    def close(self, wait=True):
        self.closed = True


def publish_embedding(spec):
    graph = Path(spec.graph)
    graph.parent.mkdir(parents=True, exist_ok=True)
    graph.write_bytes(b'graph')
    weights = graph.parent / 'model.onnx_data'
    if not weights.exists():
        weights.write_bytes(b'weights')


def test_cold_embedding_requests_share_one_download(tmp_path):
    started = threading.Event()
    release = threading.Event()
    calls = []

    def prepare(spec, cancelled):
        calls.append(spec.name)
        started.set()
        assert release.wait(5)
        assert not cancelled.is_set()
        publish_embedding(spec)

    owner = EmbeddingHub(tmp_path, factory=Engine, preparer=prepare)
    app = build_app(manager=owner)
    gate = threading.Barrier(3)
    responses = []

    def request():
        gate.wait(timeout=5)
        responses.append(app.test_client().post('/v1/embeddings', json={'input': 'text'}))

    workers = [threading.Thread(target=request) for _ in range(2)]
    try:
        for worker in workers:
            worker.start()
        gate.wait(timeout=5)
        assert started.wait(5)
        assert owner.status()['state'] == 'loading'
        release.set()
        for worker in workers:
            worker.join(timeout=5)
        assert len(responses) == 2
        assert all(response.status_code == 200 for response in responses)
        assert calls == ['bge-m3:cls512']
        assert len(owner.status()['jobs']) == 1
    finally:
        release.set()
        for worker in workers:
            worker.join(timeout=5)
        app.extensions['hub'].close()


def test_public_hub_wires_automatic_downloads_without_startup_io(tmp_path, monkeypatch):
    from hub_runtime import runtime

    embedding = tmp_path / 'embedding'
    ranker = tmp_path / 'ranker'
    calls = []
    monkeypatch.setenv('RANKWEFT_AUTO_PULL', '1')
    monkeypatch.delenv('RANKWEFT_XDNA_PROFILE', raising=False)
    monkeypatch.delenv('MODEL_HUB_RERANK_URL', raising=False)

    def prepare_embedding(root, spec, cancelled):
        calls.append((root, spec.name))
        publish_embedding(spec)

    monkeypatch.setattr(runtime, 'prepare_embedding', prepare_embedding)
    monkeypatch.setattr(EmbeddingHub, '_build', lambda self, spec: Engine(spec))
    app = build_app(
        config={'embeddings': {'model_dir': str(embedding)}, 'reranker': {'model_dir': str(ranker)}}
    )
    client = app.test_client()
    try:
        assert client.get('/api/status').status_code == 200
        assert client.get('/v1/embeddings/health').status_code == 503
        assert client.post('/v1/embeddings', json={'input': []}).status_code == 400
        assert calls == []
        assert client.post('/v1/embeddings', json={'input': 'text'}).status_code == 200
        assert calls == [(embedding, 'bge-m3:cls512')]
    finally:
        app.extensions['hub'].close()


def test_failed_download_preserves_loaded_profile_and_can_retry(tmp_path):
    existing = tmp_path / 'onnx'
    existing.mkdir()
    (existing / 'bge-m3-b1-s512.onnx').write_bytes(b'existing graph')
    (existing / 'model.onnx_data').write_bytes(b'existing weights')
    calls = []
    engines = []

    def prepare(spec, cancelled):
        calls.append(spec.name)
        if len(calls) == 1:
            raise OSError('offline')
        publish_embedding(spec)

    def factory(spec):
        engine = Engine(spec)
        engines.append(engine)
        return engine

    owner = EmbeddingHub(tmp_path, factory=factory, preparer=prepare)
    app = build_app(manager=owner)
    client = app.test_client()
    try:
        assert client.post('/v1/embeddings', json={'input': 'text'}).status_code == 200
        old = engines[0]
        body = {'model': 'bge-m3:cls1024', 'input': 'text'}
        failure = client.post('/v1/embeddings', json=body)
        assert failure.status_code == 503
        assert 'offline' in failure.json['error']
        assert owner.status()['loaded'] == 'bge-m3:cls512'
        assert not old.closed
        assert client.post('/v1/embeddings', json=body).status_code == 200
        assert old.closed and len(calls) == 2
        assert (existing / 'model.onnx_data').read_bytes() == b'existing weights'
    finally:
        app.extensions['hub'].close()


def test_cancelled_download_does_not_block_shutdown(tmp_path):
    started = threading.Event()

    def prepare(spec, cancelled):
        started.set()
        assert cancelled.wait(5)
        raise RuntimeError('download cancelled')

    owner = EmbeddingHub(tmp_path, factory=Engine, preparer=prepare)
    app = build_app(manager=owner)
    result = []
    worker = threading.Thread(
        target=lambda: result.append(app.test_client().post('/v1/embeddings', json={'input': 'text'}))
    )
    worker.start()
    assert started.wait(5)
    app.extensions['hub'].close()
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert result[0].status_code == 503


def test_invalid_and_empty_reranking_do_not_download(tmp_path):
    calls = []

    def prepare(spec, cancelled):
        calls.append(spec.name)
        graph = tmp_path / 'onnx/model_static128.onnx'
        graph.parent.mkdir(parents=True, exist_ok=True)
        graph.write_bytes(b'graph')

    owner = RerankHub(tmp_path, factory=Engine, preparer=prepare)
    app = build_app(rerank_manager=owner)
    client = app.test_client()
    try:
        assert client.post('/v1/rerank', json={'query': '', 'documents': ['a']}).status_code == 400
        empty = client.post('/v1/rerank', json={'query': 'a', 'documents': ['a'], 'top_n': 0})
        assert empty.status_code == 200
        assert empty.json == {'model': RANK_MODEL, 'results': []}
        assert calls == []
        assert client.post('/v1/rerank', json={'query': 'a', 'documents': ['a']}).status_code == 200
        assert calls == [RANK_MODEL]
    finally:
        app.extensions['hub'].close()


def test_standalone_embedding_waits_for_first_valid_request(tmp_path, monkeypatch):
    from hub_runtime import standalone

    calls = []

    class SoloEngine(Engine):
        backend = 'npu'
        max_tokens = 1024
        max_batch = 1
        providers = ['fake']

        def __init__(self, root, backend):
            self.closed = False
            self.backend = backend

        def status(self):
            return {'backend': self.backend, 'providers': self.providers}

    def prepare(root, backend, cancelled):
        calls.append((root, backend))

    monkeypatch.setattr(standalone, 'BgeM3', SoloEngine)
    owner = standalone.ModelManager(tmp_path, autoload=True, preparer=prepare)
    client = standalone.create_app(manager=owner).test_client()
    assert client.get('/health').status_code == 503
    assert client.post('/v1/embeddings', json={'input': []}).status_code == 400
    assert calls == []
    assert client.post('/v1/embeddings', json={'input': 'text'}).status_code == 200
    assert client.post('/v1/embeddings', json={'input': 'another'}).status_code == 200
    assert calls == [(tmp_path, 'npu')]
    owner.unload_embedding()


def test_standalone_reranker_waits_for_first_valid_request(tmp_path):
    from hub_runtime.standalone import create_app
    from hub_runtime.standalone_ranker import LazyReranker

    calls = []

    class SoloRanker:
        providers = ['VitisAIExecutionProvider']

        def rank(self, body):
            return {'model': RANK_MODEL, 'results': [{'index': 0, 'relevance_score': 0.5}]}

        def close(self, wait=True):
            pass

    def prepare(root, cancelled):
        calls.append(root)

    owner = LazyReranker(tmp_path, preparer=prepare, factory=lambda root: SoloRanker())
    client = create_app(rank_manager=owner).test_client()
    assert client.get('/health').status_code == 503
    assert client.post('/v1/rerank', json={'query': '', 'documents': ['a']}).status_code == 400
    response = client.post('/v1/rerank', json={'query': 'a', 'documents': ['a'], 'top_n': 0})
    assert response.status_code == 200 and response.json['results'] == []
    assert calls == []
    assert client.post('/v1/rerank', json={'query': 'a', 'documents': ['a']}).status_code == 200
    assert client.post('/v1/rerank', json={'query': 'a', 'documents': ['b']}).status_code == 200
    assert calls == [tmp_path]
    health = client.get('/health').json
    assert health['model'] == RANK_MODEL and health['npu_assigned']
    owner.close()


def test_standalone_unload_waits_for_active_embedding(tmp_path):
    from hub_runtime.standalone import ModelManager, create_app

    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    class SlowEngine(Engine):
        backend = 'npu'

        def __init__(self):
            self.closed = False

        def encode(self, texts):
            started.set()
            assert release.wait(5)
            assert not self.closed
            return super().encode(texts)

        def status(self):
            return {'backend': self.backend}

    engine = SlowEngine()
    owner = ModelManager(tmp_path, embedder=engine)
    app = create_app(manager=owner)
    responses = []
    request = threading.Thread(
        target=lambda: responses.append(app.test_client().post('/v1/embeddings', json={'input': 'text'}))
    )
    unload = threading.Thread(
        target=lambda: (app.test_client().post('/admin/embeddings/unload'), finished.set())
    )
    try:
        request.start()
        assert started.wait(5)
        unload.start()
        assert not finished.wait(0.1)
        assert not engine.closed
        release.set()
        request.join(timeout=5)
        unload.join(timeout=5)
        assert responses[0].status_code == 200
        assert engine.closed and finished.is_set()
    finally:
        release.set()
        request.join(timeout=5)
        if unload.ident is not None:
            unload.join(timeout=5)
        owner.close()


def test_standalone_shutdown_waits_for_active_rerank(tmp_path):
    from hub_runtime.standalone import create_app
    from hub_runtime.standalone_ranker import LazyReranker

    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    class SlowRanker:
        providers = ['VitisAIExecutionProvider']
        closed = False

        def rank(self, body):
            started.set()
            assert release.wait(5)
            assert not self.closed
            return {'model': RANK_MODEL, 'results': []}

        def close(self, wait=True):
            self.closed = True

    engine = SlowRanker()
    owner = LazyReranker(tmp_path, factory=lambda root: engine)
    app = create_app(rank_manager=owner)
    responses = []
    request = threading.Thread(
        target=lambda: responses.append(
            app.test_client().post('/v1/rerank', json={'query': 'a', 'documents': ['b']})
        )
    )
    shutdown = threading.Thread(target=lambda: (owner.close(), finished.set()))
    try:
        request.start()
        assert started.wait(5)
        shutdown.start()
        assert not finished.wait(0.1)
        assert not engine.closed
        release.set()
        request.join(timeout=5)
        shutdown.join(timeout=5)
        assert responses[0].status_code == 200
        assert engine.closed and finished.is_set()
    finally:
        release.set()
        request.join(timeout=5)
        if shutdown.ident is not None:
            shutdown.join(timeout=5)
        owner.close()
