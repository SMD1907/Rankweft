import json
from unittest.mock import MagicMock

import pytest

from hub_runtime.http_backend import Endpoint, UpstreamError


def test_endpoint_sends_bearer_and_json_to_configured_origin(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr('hub_runtime.http_backend.http.client.HTTPConnection', mock)
    endpoint = Endpoint('http://192.168.1.50:8767/hub/', 'test-token')
    connection = mock.return_value
    response = connection.getresponse.return_value.__enter__.return_value
    response.status = 200
    response.read.return_value = b'{"ok": true}'
    assert endpoint.json('/v1/embeddings', {'input': ['русский текст']}, timeout=8) == {'ok': True}
    mock.assert_called_once_with('192.168.1.50', 8767, timeout=8)
    method, path, body, headers = connection.request.call_args.args
    assert (method, path, json.loads(body)) == ('POST', '/hub/v1/embeddings', {'input': ['русский текст']})
    assert headers == {'Authorization': 'Bearer test-token', 'Content-Type': 'application/json'}
    connection.close.assert_called_once()


def test_upstream_non_json_response_is_a_backend_failure(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr('hub_runtime.http_backend.http.client.HTTPConnection', mock)
    response = mock.return_value.getresponse.return_value.__enter__.return_value
    response.status = 302
    response.read.return_value = b'<a href="elsewhere">moved</a>'
    with pytest.raises(UpstreamError, match='Invalid upstream JSON') as error:
        Endpoint('http://192.168.1.50:8767').json('/health', timeout=1)
    assert error.value.status == 503
    mock.return_value.request.assert_called_once()
