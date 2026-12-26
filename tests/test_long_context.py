"""Long-context suite without ONNX weights, PyTorch, or Ryzen AI hardware."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.bench_modelhub_long import check_boundary, construct_exact, run_length
from hub_runtime.embeddings import BgeM3


def fake_apis(length_guard=8192):
    seen = []

    def api(base, path, body=None, timeout=60):
        if path == '/api/tokenize':
            return {
                'truncation': False,
                'includes_special_tokens': True,
                'token_counts': [len(x.split()) + 2 for x in body['input']],
            }
        if path == '/v1/embeddings':
            texts = body['input']
            seen.extend(texts)
            count = sum(len(text.split()) + 2 for text in texts)
            if count > length_guard:
                raise RuntimeError('HTTP 400: input exceeds context')
            import base64
            import struct

            buf = base64.b64encode(struct.pack('<1024f', *([0.03125] * 1024))).decode()
            return {'usage': {'total_tokens': count}, 'data': [{'embedding': buf} for text in texts]}
        raise AssertionError(path)

    return api, seen


def test_exact_512_2048_4096_8192_and_boundaries(monkeypatch):
    from benchmarks import bench_modelhub_long as bench

    fake, seen = fake_apis()
    monkeypatch.setattr(bench, 'request_json', fake)
    for length in [512, 2048, 4096, 8192]:
        text = construct_exact('unused', 'bge-m3:long8192', length, 3)
        assert len(text.split()) + 2 == length
        elapsed, counted = bench.infer('unused', 'bge-m3:long8192', text, length, timeout=1)
        assert elapsed >= 0 and counted == length
    assert len(seen) == 4
    bad = construct_exact('unused', 'bge-m3:long8192', 8193, 5)
    assert check_boundary('unused', 'bge-m3:long8192', 8192, bad)


def test_dynamic_shape_long_8192_and_protection(monkeypatch):
    model = object.__new__(BgeM3)
    model.static_batch = model.static_seq = None
    model.max_tokens = 8192
    model.output = 'embeddings'
    model.inputs = [
        SimpleNamespace(name=k, type='tensor(int64)') for k in ('input_ids', 'attention_mask', 'position_ids')
    ]

    class Session:
        def __init__(self):
            self.lengths = []

        def run(self, _, feed):
            ids, mask, pos = [feed[k] for k in ('input_ids', 'attention_mask', 'position_ids')]
            self.lengths.append(ids.shape[1])
            assert pos[0, -1] == ids.shape[1] + 1
            assert mask.sum() == ids.shape[1]
            return [np.ones((1, 1024), dtype=np.float32)]

    model.session = Session()
    tokens = list(range(8192))
    result = model._run_batch([tokens])
    assert result.shape == (1, 1024)
    assert np.isclose(np.linalg.norm(result), 1)
    assert model.session.lengths == [8192]
    with pytest.raises(Exception, match='ONNX length'):
        model._run_batch([tokens + [99]])


def test_512_boundary_rejected(monkeypatch):
    from benchmarks import bench_modelhub_long as bench

    fake, _ = fake_apis(length_guard=512)
    monkeypatch.setattr(bench, 'request_json', fake)
    bad = bench.construct_exact('unused', 'bge-m3:baseline', 513, 0)
    assert bench.check_boundary('unused', 'bge-m3:baseline', 512, bad)


def test_long_results_report_real_token_throughput(monkeypatch):
    from benchmarks import bench_modelhub_long as bench

    fake, _ = fake_apis()
    monkeypatch.setattr(bench, 'request_json', fake)
    samples = [bench.construct_exact('unused', 'bge-m3:long8192', 512, i) for i in range(3)]
    result = run_length('unused', 'bge-m3:long8192', 512, samples, 2, 0.001, 2)
    assert result['texts'] == 3 and result['total_tokens'] == 1536
    assert result['tokens_per_second'] > 0


def test_long_cli_over_http_fake_modelhub(tmp_path):
    """Exercise model switching, exact-length requests, SKIP, and JSON output."""
    import base64
    import json
    import struct
    import subprocess
    import sys
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    response_vector = base64.b64encode(struct.pack('<1024f', *([0.03125] * 1024))).decode()
    state = {'model': None}
    specs = [
        {'name': 'bge-m3:baseline', 'available': True, 'graph': 'fake-512'},
        {'name': 'bge-m3:long8192', 'available': True, 'graph': 'fake-8192'},
    ]

    class API(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, code, data):
            body = json.dumps(data).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/api/tags':
                return self.send(200, {'models': specs})
            if self.path == '/api/jobs/ready':
                return self.send(200, {'state': 'ready', 'error': None})
            if self.path == '/api/ps':
                n = 512 if state['model'] == 'bge-m3:baseline' else 8192
                return self.send(200, {'model_status': {'max_tokens': n}})
            return self.send(404, {'error': 'not found'})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path == '/api/load':
                state['model'] = body['model']
                return self.send(202, {'job_id': 'ready'})
            if self.path == '/api/tokenize':
                return self.send(
                    200,
                    {
                        'truncation': False,
                        'includes_special_tokens': True,
                        'token_counts': [len(x.split()) + 2 for x in body['input']],
                    },
                )
            if self.path == '/v1/embeddings':
                lengths = [len(x.split()) + 2 for x in body['input']]
                max_tokens = 512 if state['model'] == 'bge-m3:baseline' else 8192
                if any(length > max_tokens for length in lengths):
                    return self.send(400, {'error': 'context overflow'})
                return self.send(
                    200,
                    {
                        'usage': {'total_tokens': sum(lengths)},
                        'data': [{'embedding': response_vector} for _ in lengths],
                    },
                )
            return self.send(404, {'error': 'not found'})

    server = ThreadingHTTPServer(('127.0.0.1', 0), API)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        report = tmp_path / 'long.json'
        path = Path(__file__).resolve().parents[1] / 'benchmarks' / 'bench_modelhub_long.py'
        proc = subprocess.run(
            [
                sys.executable,
                str(path),
                '--url',
                f'http://127.0.0.1:{server.server_port}',
                '--models',
                'bge-m3:baseline,bge-m3:long8192',
                '--lengths',
                '512,2048,8192',
                '--samples',
                '1',
                '--json',
                str(report),
                '--progress-interval',
                '.001',
            ],
            capture_output=True,
            text=True,
            timeout=25,
        )
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert 'SKIP' in proc.stdout and '8193 tokens rejected' in proc.stdout
    data = json.loads(report.read_text())
    assert len(data['runs']) == 4  # baseline 512 + long 512, 2048, 8192
    assert data['boundary_checks'] == {'bge-m3:baseline': True, 'bge-m3:long8192': True}
    assert len(data['shared_speedups']) == 1
