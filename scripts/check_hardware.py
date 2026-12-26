"""Smoke-test installed, cached BGE profiles on isolated loopback ports (Linux)."""

import argparse
import json
import math
import os
import signal
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen

from hub_runtime.bulk import ROOT, model_dir
from hub_runtime.contracts import DIMENSIONS, RANK_MODEL

VITIS = 'VitisAIExecutionProvider'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def available_memory():
    line = next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    return int(line.split()[1]) / 1024**2


@contextmanager
def server(config=None):
    require(available_memory() >= 4, 'Less than 4 GiB available')
    with socket.create_server(('127.0.0.1', 0)) as bound:
        port = bound.getsockname()[1]
    command = (
        [str(ROOT / 'run-model-hub'), '--config', str(config), '--port', str(port)]
        if config
        else [str(ROOT / 'run-npu-server')]
    )
    env = dict(
        os.environ,
        NPU_PORT=str(port),
        NPU_BIND='127.0.0.1',
        NPU_SERVICE='rerank',
        MODEL_HUB_REQUIRE_CACHE='1',
        EMBEDDING_RAM_CACHE='0',
    )
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(
            command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:

            def call(path, body=None):
                require(proc.poll() is None, 'Server exited before the response')
                request = Request(
                    f'http://127.0.0.1:{port}' + path,
                    data=json.dumps(body).encode() if body is not None else None,
                    headers={'Content-Type': 'application/json'},
                )
                with urlopen(request, timeout=90) as response:
                    return json.load(response)

            deadline = time.monotonic() + 90
            while True:
                try:
                    call('/health')
                    break
                except OSError:
                    require(time.monotonic() < deadline, 'Server startup timed out')
                    time.sleep(0.25)
            yield call
        except BaseException:
            print(
                os.pread(log.fileno(), 8192, max(0, os.fstat(log.fileno()).st_size - 8192)).decode(
                    errors='replace'
                )
            )
            raise
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def check_rank(call):
    result = call('/v1/rerank', {'query': 'Где растёт сосна?', 'documents': ['В лесу', 'В городе', 'В лесу']})
    health = call('/health')
    require(
        health['model'] == result['model'] == RANK_MODEL
        and health['npu_assigned'] is True
        and VITIS in health['providers'],
        'Reranker NPU assignment missing',
    )
    scores = {item['index']: item['relevance_score'] for item in result['results']}
    require(
        set(scores) == {0, 1, 2} and scores[0] == scores[2] and all(0 <= x <= 1 for x in scores.values()),
        'Invalid reranker response',
    )
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('bge-m3:cls512', 'bge-m3:cls1024'), default='bge-m3:cls1024')
    args = parser.parse_args()
    require(os.access('/dev/accel/accel0', os.R_OK | os.W_OK), 'NPU is not accessible')
    config = {
        'server': {'runtime': 'sdk', 'admin_token': None},
        'embeddings': {'model_dir': str(model_dir()), 'ram_cache': 0},
        'remote_embeddings': {'url': None},
        'reranker': {'url': None},
        'models': {},
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'smoke.json'
        path.write_text(json.dumps(config))
        with server(path) as call:
            require(not call('/api/status')['loaded'], 'Expected cold startup')
            result = call('/v1/embeddings', {'model': args.profile, 'input': 'Проверка поиска'})
            vector = result['data'][0]['embedding']
            health = call('/v1/embeddings/health')
            require(len(vector) == DIMENSIONS and abs(math.hypot(*vector) - 1) < 1e-4, 'Invalid embedding')
            require(
                health['variant'] == result['variant'] == args.profile
                and health['location'] == 'local'
                and VITIS in health['providers']
                and health['npu_assignment']['npu'] > 0,
                'Missing NPU evidence',
            )
            print(args.profile, health['npu_assignment'], 'OK', flush=True)
            require(
                call('/api/unload', {'model': args.profile, 'wait': True})['state'] == 'unloaded',
                'Unload failed',
            )
            scores = check_rank(call)
            print('Hub rerank OK', flush=True)
        with server() as call:
            standalone = check_rank(call)
            require(all(abs(scores[i] - standalone[i]) < 1e-4 for i in scores), 'Inconsistent scores')
            print('Standalone rerank OK', flush=True)


if __name__ == '__main__':
    main()
