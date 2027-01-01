import io
import json
import threading
import time
from contextlib import contextmanager
from unittest.mock import Mock

import pytest
from test_manager import FakeEngine, wait_job

from hub_runtime.app import build_app
from hub_runtime.embedding_manager import EmbeddingHub
from hub_runtime.flm import FLM_MODELS, FlmHub, FlmProcess
from hub_runtime.manager import ModelSpec


class Upstream(io.BytesIO):
    status = 200

    def getheaders(self):
        return [('Content-Type', 'text/event-stream'), ('Connection', 'close')]


class FakeFlm:
    def __init__(self, spec):
        self.name = spec.name
        self.running = True
        self.requests = []

    def status(self):
        return {'model': self.name, 'running': self.running}

    def close(self, wait=True):
        self.running = False

    def connect(self):
        engine = self

        class Connection:
            def request(self, method, path, body, headers):
                engine.requests.append((method, path, json.loads(body)))

            def getresponse(self):
                return Upstream(b'data: {"choices":[]}\n\ndata: [DONE]\n\n')

            def close(self):
                pass

        return Connection()


@pytest.fixture
def flm_app(monkeypatch):
    monkeypatch.setattr('hub_runtime.flm.shutil.which', lambda _: '/usr/bin/flm')
    engines = []

    def factory(spec):
        engine = FakeFlm(spec)
        engines.append(engine)
        return engine

    hub = FlmHub(factory, idle_seconds=0.15)
    try:
        yield build_app(flm_manager=hub), hub, engines
    finally:
        hub.close()


def test_ocr_proxy_holds_model_for_stream_and_then_expires(flm_app):
    app, hub, engines = flm_app
    client = app.test_client()
    name = FLM_MODELS[0]
    payload = {
        'model': name,
        'stream': True,
        'messages': [
            {
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': 'Формула'},
                    {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,eA=='}},
                ],
            }
        ],
    }
    stream = client.post('/v1/chat/completions', json=payload, buffered=False)
    try:
        assert stream.status_code == 200
        assert stream.mimetype == 'text/event-stream'
        assert engines[0].requests == [('POST', '/v1/chat/completions', payload)]
        time.sleep(0.2)
        status = client.get('/api/ps').json
        assert status['flm']['active_requests'] == 1
        assert status['flm']['idle_seconds_remaining'] is None
        assert client.get('/v1/embeddings/health').status_code == 503
    finally:
        stream.close()
    warm = client.post('/v1/chat/completions', json={**payload, 'stream': False})
    assert warm.status_code == 200 and len(engines) == 1
    deadline = time.monotonic() + 2
    while engines[0].running and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not engines[0].running
    assert hub.status()['loaded'] is None


def test_concurrent_cold_requests_share_one_process_and_restart_dead_child(flm_app):
    app, hub, engines = flm_app
    name = FLM_MODELS[1]
    gate = threading.Barrier(2)
    statuses = []

    def request():
        gate.wait(timeout=2)
        response = app.test_client().post('/api/generate', json={'model': name, 'stream': False})
        statuses.append(response.status_code)

    workers = [threading.Thread(target=request) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=3)
    assert statuses == [200, 200]
    assert len(engines) == 1
    engines[0].running = False
    client = app.test_client()
    assert hub.status()['loaded'] is None
    assert client.post('/api/chat', json={'model': name, 'stream': False}).status_code == 200
    assert len(engines) == 2
    assert client.post('/api/unload', json={'model': name, 'wait': True}).status_code == 200
    assert not engines[1].running


def test_first_generation_request_pulls_model_before_start(monkeypatch):
    monkeypatch.setattr('hub_runtime.flm.shutil.which', lambda _: '/usr/bin/flm')
    calls = []

    def prepare(spec, cancelled):
        calls.append(('pull', spec.name))
        assert not cancelled.is_set()

    def factory(spec):
        calls.append(('start', spec.name))
        return FakeFlm(spec)

    name = FLM_MODELS[0]
    hub = FlmHub(factory, preparer=prepare)
    app = build_app(flm_manager=hub)
    client = app.test_client()
    try:
        assert client.get('/api/status').status_code == 200
        assert calls == []
        assert client.post('/api/generate', json={'model': name, 'stream': False}).status_code == 200
        assert calls == [('pull', name), ('start', name)]
        assert client.post('/api/unload', json={'model': name, 'wait': True}).status_code == 200
        assert client.post('/api/generate', json={'model': name, 'stream': False}).status_code == 200
        assert calls == [('pull', name), ('start', name), ('start', name)]
    finally:
        app.extensions['hub'].close()


def test_flm_unload_preserves_loaded_embedding_profile(flm_app, tmp_path):
    _, flm, _ = flm_app
    (tmp_path / 'onnx').mkdir()
    (tmp_path / 'onnx' / 'bge-m3-b1-s512.onnx').touch()
    (tmp_path / 'onnx' / 'model.onnx_data').touch()
    embedding = EmbeddingHub(tmp_path, factory=FakeEngine)
    assert wait_job(embedding, embedding.schedule('bge-m3:cls512'))['state'] == 'ready'
    client = build_app(embedding, flm).test_client()
    model = FLM_MODELS[0]
    assert client.post('/api/load', json={'model': model, 'wait': True}).status_code == 200
    assert client.get('/v1/embeddings/health').json['variant'] == 'bge-m3:cls512'
    assert client.post('/api/unload', json={'model': model, 'wait': True}).status_code == 200
    assert client.get('/v1/embeddings/health').json['variant'] == 'bge-m3:cls512'


def test_process_waits_for_model_and_uses_original_library_path(monkeypatch):
    name = FLM_MODELS[0]
    spec = ModelSpec(name, 'npu', 'flm', 'flm', None, None, True)
    socket = Mock()
    socket.getsockname.return_value = ('127.0.0.1', 23145)

    @contextmanager
    def bind(address):
        assert address == ('127.0.0.1', 0)
        yield socket

    process = Mock()
    process.poll.return_value = None
    launch = Mock(return_value=process)
    connection = Mock()
    connection.getresponse.return_value = Upstream(json.dumps({'data': [{'id': name}]}).encode())
    monkeypatch.setattr('hub_runtime.generation.socket.create_server', bind)
    monkeypatch.setattr('hub_runtime.generation.HTTPConnection', Mock(return_value=connection))
    monkeypatch.setattr('hub_runtime.generation.subprocess.Popen', launch)
    monkeypatch.setenv('MODEL_HUB_API_TOKEN', 'private')
    monkeypatch.setenv('LD_LIBRARY_PATH', '/sdk-libs')
    monkeypatch.setenv('MODEL_HUB_ORIGINAL_LD_LIBRARY_PATH', '/host-libs')
    engine = FlmProcess(spec)
    assert engine.status()['running']
    connection.request.assert_called_once_with('GET', '/v1/models')
    assert launch.call_args.args[0][:7] == ['flm', 'serve', name, '--host', '127.0.0.1', '--port', '23145']
    (command,) = launch.call_args.args
    assert command[command.index('--pmode') + 1] == 'turbo'
    assert 'MODEL_HUB_API_TOKEN' not in launch.call_args.kwargs['env']
    assert launch.call_args.kwargs['env']['LD_LIBRARY_PATH'] == '/host-libs'
    engine.close()
    process.terminate.assert_called_once()
    process.wait.assert_called_once_with(timeout=5)
