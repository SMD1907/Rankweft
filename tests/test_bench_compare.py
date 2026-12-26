"""Self-contained HTTP integration tests of BGE-M3 vs Ollama benchmark (no models)."""

import base64
import json
import struct
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VECTOR = base64.b64encode(struct.pack('<1024f', *([0.03125] * 1024))).decode()


@contextmanager
def fake_services(*, missing_model=False, wrong_port=False):
    history = {'server': [], 'ollama': []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, value):
            raw = json.dumps(value).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == '/v1/embeddings/health' and not wrong_port:
                return self.reply(
                    200,
                    {
                        'model': 'BAAI/bge-m3',
                        'dimensions': 1024,
                        'backend': 'cpu',
                        'providers': ['CPUExecutionProvider'],
                    },
                )
            if self.path == '/api/tags':
                return self.reply(200, {'models': ([] if missing_model else [{'name': 'bge-m3:latest'}])})
            return self.reply(404, {'error': 'not found'})

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            time.sleep(0.05)
            if self.path == '/v1/embeddings':
                history['server'].extend(data['input'])
                return self.reply(
                    200,
                    {
                        'model': 'BAAI/bge-m3',
                        'data': [{'embedding': VECTOR} for _ in data['input']],
                        'usage': {'total_tokens': 12 * len(data['input'])},
                    },
                )
            if self.path == '/api/embed':
                assert data['model'] == 'bge-m3'
                assert data['truncate'] is False
                history['ollama'].extend(data['input'])
                return self.reply(
                    200,
                    {
                        'model': 'bge-m3:latest',
                        'embeddings': [[0.03125] * 1024 for _ in data['input']],
                        'prompt_eval_count': 12 * len(data['input']),
                    },
                )
            return self.reply(404, {'error': 'not found'})

    http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{http.server_port}', history
    finally:
        http.shutdown()
        http.server_close()
        thread.join(timeout=3)


def command(base, *args):
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / 'benchmarks' / 'bench_embeddings_vs_ollama.py'),
            '--server-url',
            base + '/v1/embeddings',
            '--ollama-url',
            base + '/api/embed',
            *args,
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )


def test_compare_progress_and_same_inputs():
    with fake_services() as (base, history):
        result = command(
            base,
            '--total',
            '9',
            '--batch',
            '3',
            '--concurrency',
            '2',
            '--warmup',
            '1',
            '--words',
            '20',
            '--progress-interval',
            '0.01',
            '--cosine',
        )
    assert result.returncode == 0, result.stderr
    assert 'ИТОГ:' in result.stdout
    assert 'Cosine similarity: 1.000000' in result.stdout
    assert '[Наш сервер]' in result.stderr and '[Ollama]' in result.stderr
    assert '0/9' in result.stderr and '9/9' in result.stderr
    # warmups and timed chunks must match exactly, regardless of completion order
    assert sorted(history['server']) == sorted(history['ollama'])
    assert len(history['server']) == 12 + 1  # warmup 3 + timed 9 + cosine 1


def test_missing_ollama_model_helpful():
    with fake_services(missing_model=True) as (base, _):
        result = command(base, '--total', '2')
    assert result.returncode == 1
    assert 'ollama pull bge-m3' in result.stderr


def test_old_server_helpful_404():
    with fake_services(wrong_port=True) as (base, _):
        result = command(base, '--total', '2')
    assert result.returncode == 1
    assert 'systemd-ранкер' in result.stderr
