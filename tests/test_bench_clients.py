"""Protocol-level tests with fake HTTP responses, no ONNX/NPU required."""

import importlib.util
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'benchmarks' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def api_server(mode):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def get(self, code, payload):
            raw = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == '/v1/embeddings/health' and mode == 'embedding':
                return self.get(
                    200,
                    {
                        'model': 'BAAI/bge-m3',
                        'dimensions': 1024,
                        'backend': 'cpu',
                        'providers': ['CPUExecutionProvider'],
                    },
                )
            if self.path == '/health' and mode == 'reranker-old':
                return self.get(
                    200,
                    {
                        'model': 'BAAI/bge-reranker-v2-m3',
                        'npu_assigned': True,
                        'providers': ['VitisAIExecutionProvider'],
                    },
                )
            self.get(404, {'error': 'Not found'})

        def do_POST(self):
            size = int(self.headers['Content-Length'])
            payload = json.loads(self.rfile.read(size))
            if self.path == '/v1/embeddings' and mode == 'embedding':
                return self.get(
                    200,
                    {
                        'model': 'BAAI/bge-m3',
                        'data': [{'embedding': 'ZmFrZQ=='} for _ in payload['input']],
                        'usage': {'total_tokens': len(payload['input']) * 20},
                    },
                )
            if self.path == '/v1/rerank' and mode == 'reranker-old':
                return self.get(
                    200,
                    {
                        'model': 'BAAI/bge-reranker-v2-m3',
                        'results': [
                            {'index': i, 'relevance_score': 0.3} for i in range(len(payload['documents']))
                        ],
                    },
                )
            self.get(404, {'error': 'Not found'})

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}'
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_embedding_benchmark_detects_old_systemd_reranker():
    benchmark = load('bench_embeddings')
    with api_server('reranker-old') as host:
        with pytest.raises(RuntimeError, match='systemd reranker'):
            benchmark.health_check(host + '/v1/embeddings', 2)


def test_embedding_benchmark_api():
    benchmark = load('bench_embeddings')
    with api_server('embedding') as host:
        assert benchmark.health_check(host + '/v1/embeddings', 2)['dimensions'] == 1024
        latency, tokens = benchmark.post(host + '/v1/embeddings', ['hello', 'world'], 2)
        assert latency >= 0 and tokens == 40


def test_reranker_benchmark_supports_original_health_format():
    benchmark = load('bench_reranker')
    with api_server('reranker-old') as host:
        benchmark.ensure_npu(host + '/v1/rerank', 2)
        ms = benchmark.post_rerank(host + '/v1/rerank', 'query', ['a', 'b'], 2)
        assert ms >= 0


@pytest.mark.parametrize('remote', [False, True])
def test_embedding_benchmark_warms_cold_model_before_measurement(monkeypatch, capsys, remote):
    import io
    import sys
    from urllib.error import HTTPError

    from benchmarks import bench_embeddings as benchmark

    requests = []

    def request(req, timeout):
        requests.append(req)
        if req.get_method() == 'GET':
            if not remote:
                body = io.BytesIO(b'{"loaded":null,"state":"idle","error":"No loaded BGE-M3 model"}')
                raise HTTPError(req.full_url, 503, 'Cold', {}, body)
            data = {
                'model': 'BAAI/bge-m3',
                'dimensions': 1024,
                'location': 'remote',
                'backend': 'cuda',
                'state': 'idle',
                'providers': [],
            }
        else:
            count = len(json.loads(req.data)['input'])
            data = {
                'model': 'BAAI/bge-m3',
                'data': [{'embedding': 'fixture'}] * count,
                'usage': {'total_tokens': count * 20},
            }
        response = io.BytesIO(json.dumps(data).encode())
        response.headers = {'X-Embedding-Location': 'remote'}
        return response

    monkeypatch.setattr(benchmark, 'urlopen', request)
    args = ['bench_embeddings', '--total', '2', '--batch', '1', '--warmup', '0']
    if remote:
        args.append('--require-remote')
    monkeypatch.setattr(sys, 'argv', args)
    assert benchmark.main() == 0
    assert [req.get_method() for req in requests] == ['GET', 'POST', 'POST', 'POST']
    out = capsys.readouterr().out
    assert 'warmup 1/1' in out
    assert 'chunks=2 requests=2' in out


def test_embedding_benchmark_reports_remote_probe_error_before_post(monkeypatch, capsys):
    import io
    import sys
    from urllib.error import HTTPError

    from benchmarks import bench_embeddings as benchmark

    error_status = {
        'loaded': None,
        'state': 'idle',
        'embedding_route': {'state': 'remote_unavailable', 'last_error': 'Wi-Fi SSID is not active'},
    }

    def request(req, timeout):
        assert req.get_method() == 'GET'
        raise HTTPError(req.full_url, 503, 'Cold', {}, io.BytesIO(json.dumps(error_status).encode()))

    monkeypatch.setattr(benchmark, 'urlopen', request)
    monkeypatch.setattr(sys, 'argv', ['bench_embeddings', '--require-remote'])
    assert benchmark.main() == 1
    assert 'PC route unavailable: Wi-Fi SSID is not active' in capsys.readouterr().err


def test_embedding_benchmark_rejects_local_fallback(monkeypatch):
    import io

    from benchmarks import bench_embeddings as benchmark

    response = io.BytesIO(b'{}')
    response.headers = {'X-Embedding-Location': 'local'}
    monkeypatch.setattr(benchmark, 'urlopen', lambda *args, **kwargs: response)
    with pytest.raises(RuntimeError, match='route changed to local'):
        benchmark.post('http://127.0.0.1:8767/v1/embeddings', ['hello'], 2, require_remote=True)
