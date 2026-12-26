import time

import pytest

from hub_runtime.embedding_manager import EmbeddingHub
from hub_runtime.manager import HubBusy


class FakeEngine:
    def __init__(self, spec):
        self.spec = spec
        self.closed = False

    def status(self):
        return {
            'model': self.spec.name,
            'backend': self.spec.backend,
            'providers': ['VitisAIExecutionProvider'],
        }

    def close(self, wait=True):
        self.closed = True

    def encode(self, texts):
        return [[0.0] * 1024 for _ in texts], len(texts) * 2


def wait_job(hub, job, timeout=5):
    if job['job_id'] is None:
        return hub.status()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        current = hub.job(job['job_id'])
        if current['state'] in ('ready', 'failed', 'unloaded'):
            return current
        time.sleep(0.005)
    raise TimeoutError(job)


def hub_fixture(tmp_path, delay=0):
    root = tmp_path / 'bge-m3'
    root.mkdir()
    (root / 'onnx').mkdir()
    for filename in ('bge-m3-b1-s512.onnx', 'model.onnx_data'):
        (root / 'onnx' / filename).write_bytes(b'x' * 40)
    engines = []

    def factory(spec):
        time.sleep(delay)
        result = FakeEngine(spec)
        engines.append(result)
        return result

    return EmbeddingHub(root, factory=factory), engines


def test_catalog_checks_external_weights_and_aliases(tmp_path):
    hub, _ = hub_fixture(tmp_path)
    catalog = hub.catalog()
    assert catalog['bge-m3:cls512'].available
    assert set(catalog) == {'bge-m3:cls512', 'bge-m3:cls1024'}
    assert not catalog['bge-m3:cls1024'].available
    (hub.root / 'onnx' / 'bge-m3-b1-s1024.onnx').write_bytes(b'graph')
    profile = hub.catalog()['bge-m3:cls1024']
    assert profile.available and profile.seq == 1024 and profile.batch == 1


def test_unload_drains_requests_and_releases_old(tmp_path):
    hub, engines = hub_fixture(tmp_path, delay=0.01)
    assert wait_job(hub, hub.schedule('bge-m3:cls512'))['state'] == 'ready'
    old = engines[0]
    with hub.use('bge-m3:cls512') as instance:
        assert instance is old
        change = hub.schedule(unload=True)
        time.sleep(0.05)
        assert hub.job(change['job_id'])['state'] == 'draining'
        assert not old.closed
        with pytest.raises(HubBusy):
            with hub.use('bge-m3:cls512'):
                pass
    assert wait_job(hub, change)['state'] == 'unloaded'
    assert old.closed
    assert hub.status()['loaded'] is None


def test_async_compilation_status_and_busy_rejection(tmp_path):
    hub, _ = hub_fixture(tmp_path, delay=0.1)
    job = hub.schedule('bge-m3:cls512')
    assert hub.status()['state'] == 'loading'
    with pytest.raises(HubBusy):
        hub.schedule(unload=True)
    assert wait_job(hub, job)['state'] == 'ready'
    assert hub.schedule('bge-m3:cls512')['state'] == 'ready'


def test_failure_is_reported_and_hub_remains_healthy(tmp_path):
    hub, _ = hub_fixture(tmp_path)

    def fail(spec):
        raise RuntimeError('simulated NPU compiler error')

    hub._factory = fail
    result = wait_job(hub, hub.schedule('bge-m3:cls512'))
    assert result['state'] == 'failed'
    assert 'compiler error' in result['error']
    assert hub.status()['state'] == 'idle'
    assert hub.status()['loaded'] is None


def test_retired_model_does_not_unload_running_model(tmp_path):
    hub, engines = hub_fixture(tmp_path)
    wait_job(hub, hub.schedule('bge-m3:cls512'))
    with pytest.raises(KeyError):
        hub.schedule('bge-m3:npu2056')
    assert not engines[0].closed
    assert hub.status()['loaded'] == 'bge-m3:cls512'


def test_wait_job_timeout_does_not_cancel_loading(tmp_path):
    import threading

    hub, _ = hub_fixture(tmp_path)
    ready = threading.Event()

    def load(spec):
        assert ready.wait(5)
        return FakeEngine(spec)

    hub._factory = load
    try:
        job_id = hub.schedule('bge-m3:cls512')['job_id']
        assert hub.wait_job(job_id, timeout=0) is None
        ready.set()
        result = hub.wait_job(job_id, timeout=5)
        assert result['state'] == 'ready'
        result.clear()
        assert hub.job(job_id)['state'] == 'ready'
    finally:
        ready.set()
        hub.close()
