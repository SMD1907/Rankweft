"""Direct, bounded JSON requests to explicitly configured HTTP services."""

import http.client
import json
from urllib.parse import urlsplit


class UpstreamError(RuntimeError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Endpoint:
    def __init__(self, url, token=None):
        target = urlsplit(url)
        if (
            target.scheme not in ('http', 'https')
            or not target.hostname
            or target.username
            or target.password
            or target.query
            or target.fragment
        ):
            raise ValueError('Expected an HTTP(S) base URL without credentials, query or fragment')
        self.host = target.hostname
        self.port = target.port
        self.base_path = target.path.rstrip('/')
        self.connection = (
            http.client.HTTPSConnection if target.scheme == 'https' else http.client.HTTPConnection
        )
        self.headers = {'Authorization': f'Bearer {token}'} if token else {}

    def json(self, path, body=None, *, timeout, max_bytes=8 * 1024 * 1024):
        connection = self.connection(self.host, self.port, timeout=timeout)
        try:
            headers = self.headers.copy()
            if body is not None:
                body = json.dumps(body, ensure_ascii=False).encode('utf-8')
                headers['Content-Type'] = 'application/json'
            connection.request('GET' if body is None else 'POST', self.base_path + path, body, headers)
            with connection.getresponse() as response:
                raw = response.read(max_bytes + 1)
                if len(raw) > max_bytes:
                    raise UpstreamError(503, 'Upstream response exceeds size limit')
                try:
                    data = json.loads(raw)
                except (ValueError, UnicodeError) as exc:
                    raise UpstreamError(503, f'Invalid upstream JSON (HTTP {response.status})') from exc
                if not isinstance(data, dict):
                    raise UpstreamError(503, 'Upstream response must be a JSON object')
                if response.status != 200:
                    raise UpstreamError(response.status, str(data.get('error', f'HTTP {response.status}')))
                return data
        except (OSError, http.client.HTTPException) as exc:
            raise UpstreamError(503, f'{self.host}: {exc}') from exc
        finally:
            connection.close()
