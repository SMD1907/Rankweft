"""Public HTTP contracts shared by both launchers, without requiring model files."""

import base64
from types import SimpleNamespace

import numpy as np
import pytest
from test_model_hub_routing import EmbedEngine, embedding

from hub_runtime.app import build_app
from hub_runtime.contracts import Busy, InputTooLong
from hub_runtime.standalone import create_app


class CpuEngine(EmbedEngine):
    backend = 'cpu'

    def __init__(self):
        super().__init__(SimpleNamespace(seq=8192, backend='cpu', name='BAAI/bge-m3'))


@pytest.fixture(params=['standalone', 'hub'])
def client(request, tmp_path):
    if request.param == 'standalone':
        yield create_app(embedder=CpuEngine()).test_client()
    else:
        app = build_app(manager=embedding(tmp_path))
        try:
            yield app.test_client()
        finally:
            app.extensions['hub'].close()


@pytest.mark.parametrize(
    'bad',
    [
        {'input': []},
        {'input': ['a', None]},
        {'input': 'x' * 200001},
        {'input': 'a', 'dimensions': 512},
        {'input': 'a', 'encoding_format': 'hex'},
        {'input': 'a', 'model': 'unknown'},
        [],
        None,
    ],
    ids=['empty', 'not-string', 'too-long', 'dimensions', 'encoding', 'model', 'array', 'null'],
)
def test_bad_requests_do_not_run_encoder(client, bad, monkeypatch):
    def fail(*args):
        pytest.fail('invalid input reached inference')

    monkeypatch.setattr(EmbedEngine, 'encode', fail)
    assert client.post('/v1/embeddings', json=bad).status_code == 400


@pytest.mark.parametrize(
    ('error', 'status'), [(InputTooLong(), 400), (Busy(), 429), (RuntimeError('sensitive'), 503)]
)
def test_error_mapping(client, error, status, monkeypatch):
    def fail(*args):
        raise error

    monkeypatch.setattr(EmbedEngine, 'encode', fail)
    response = client.post('/v1/embeddings', json={'input': 'тест'})
    assert response.status_code == status
    assert b'sensitive' not in response.data


def test_openai_float_and_base64_serialization(client):
    body = {'input': ['тест', 'test'], 'model': 'BAAI/bge-m3'}
    floats = client.post('/v1/embeddings', json=body).get_json()
    packed = client.post('/v1/embeddings', json={**body, 'encoding_format': 'base64'}).get_json()
    assert packed['usage'] == floats['usage'] == {'total_tokens': 6, 'prompt_tokens': 6}
    assert [row['index'] for row in packed['data']] == [0, 1]
    for i, row in enumerate(packed['data']):
        vector = np.frombuffer(base64.b64decode(row['embedding'], validate=True), dtype='<f4')
        assert len(vector) == 1024
        np.testing.assert_array_equal(vector, floats['data'][i]['embedding'])


def test_hub_admin_requires_both_loopback_and_token(tmp_path):
    app = build_app(manager=embedding(tmp_path), config={'server': {'admin_token': 'test'}})
    client = app.test_client()
    try:
        headers = {'Authorization': 'Bearer test'}
        for path in ('/api/load', '/api/unload', '/v1/rerank', '/api/rerank'):
            assert client.post(path, json={}).status_code == 403
            assert (
                client.post(
                    path, json={}, headers=headers, environ_base={'REMOTE_ADDR': '192.0.2.1'}
                ).status_code
                == 403
            )
        assert (
            client.post(
                '/api/load', json={'model': 'bge-m3:cls512', 'wait': True}, headers=headers
            ).status_code
            == 200
        )
        assert client.get('/api/jobs/does-not-exist').status_code == 404
        assert client.get('/api/show?model=unknown').status_code == 404
        assert client.get('/api/version').get_json()['product'] == 'Rankweft'
        assert client.post('/api/load', json={'model': 'unknown'}, headers=headers).status_code == 404
        assert (
            client.post('/api/unload', json={'timeout': 'bad', 'wait': True}, headers=headers).status_code
            == 400
        )
        assert client.post('/api/unload', headers=headers).status_code == 202
    finally:
        app.extensions['hub'].close()


def test_standalone_discovery_and_unload(monkeypatch):
    monkeypatch.setenv('MODEL_ADMIN_TOKEN', 'test')
    app = create_app(embedder=CpuEngine())
    client = app.test_client()
    assert client.get('/v1/embeddings/health').status_code == 200
    assert client.get('/v1/models').json['data'][1]['loaded']
    assert client.get('/v1/models/BAAI/bge-m3').json['loaded']
    assert client.get('/v1/models/invalid').status_code == 404
    assert client.post('/rerank', json={}).status_code == 503
    assert client.post('/admin/embeddings/unload').status_code == 403
    headers = {'Authorization': 'Bearer test'}
    assert client.post('/admin/embeddings/unload', headers=headers).json['unloaded']
    assert client.get('/healthz').status_code == 503
    assert client.get('/v1/embeddings/health').status_code == 503
    assert client.post('/embeddings', json={'input': 'a'}).status_code == 503
    assert (
        client.post('/admin/embeddings/load', headers=headers, json={'backend': 'invalid'}).status_code == 400
    )


def test_standalone_requires_npu_on_first_request_and_reload(tmp_path, monkeypatch):
    from unittest.mock import Mock, call

    from hub_runtime import standalone

    load = Mock(side_effect=RuntimeError('NPU unavailable'))
    monkeypatch.setenv('NPU_EMBEDDING_DIR', str(tmp_path))
    monkeypatch.setenv('NPU_SERVICE', 'embeddings')
    monkeypatch.delenv('EMBEDDING_BACKEND', raising=False)
    monkeypatch.delenv('MODEL_ADMIN_TOKEN', raising=False)
    monkeypatch.delenv('RANKWEFT_AUTO_PULL', raising=False)
    monkeypatch.setattr(standalone, 'BgeM3', load)

    def serve(app, **kwargs):
        client = app.test_client()
        assert client.get('/health').status_code == 503
        assert client.post('/v1/embeddings', json={'input': 'text'}).status_code == 503

    monkeypatch.setattr(standalone, 'serve', serve)
    standalone.main()
    client = create_app().test_client()
    url = '/admin/embeddings/load'
    assert client.post(url, json={}).status_code == 503
    assert client.post(url, json={'backend': None}).status_code == 400
    assert load.call_args_list == [call(tmp_path, 'npu')] * 2
    load.reset_mock()
    load.side_effect = None
    load.return_value = CpuEngine()
    assert client.post(url, json={'backend': 'cpu'}).status_code == 200
    assert client.post(url, json={}).status_code == 200
    load.assert_called_once_with(tmp_path, 'cpu')


def test_malformed_commands_cannot_change_active_models(tmp_path, monkeypatch):
    from unittest.mock import Mock

    monkeypatch.delenv('MODEL_ADMIN_TOKEN', raising=False)
    admin = Mock()
    solo = create_app(manager=admin).test_client()
    for path in ('/admin/embeddings/load', '/admin/embeddings/unload'):
        for data in ('{', 'false', '[]', 'null'):
            assert solo.post(path, data=data, content_type='application/json').status_code == 400
    admin.load_embedding.assert_not_called()
    admin.unload_embedding.assert_not_called()

    app = build_app(manager=embedding(tmp_path))
    try:
        client = app.test_client()
        for value in (False, 0, [], '', None):
            assert client.post('/api/unload', json={'model': value}).status_code == 400
        assert client.get('/api/status').json['jobs'] == []
    finally:
        app.extensions['hub'].close()
