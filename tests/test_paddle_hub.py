import io
import json
import os
import shutil
import signal
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, call

import pytest

from hub_runtime.app import build_app
from hub_runtime.generation import GenerationProcess
from hub_runtime.manager import ModelSpec
from hub_runtime.paddle import PADDLE_MODEL, PaddleHub, native_paddle_command


class Response(io.BytesIO):
    status = 200

    def getheaders(self):
        return [('Content-Type', 'application/json')]


def test_paddle_hub_loads_on_request_and_proxies_images(monkeypatch):
    engines = []

    class Engine:
        def __init__(self):
            self.running = True
            self.connection = Mock()
            self.connection.getresponse.return_value = Response(
                b'{"choices":[{"message":{"content":"x=1"}}]}'
            )

        def status(self):
            return {'running': self.running, 'backend': 'rocm'}

        def connect(self):
            return self.connection

        def close(self, wait=True):
            self.running = False

    def start(manager, spec):
        assert spec.name == PADDLE_MODEL
        engine = Engine()
        engines.append(engine)
        return engine

    monkeypatch.setattr(PaddleHub, '_build', start)
    app = build_app(config={'paddle': {'enabled': True, 'python': sys.executable}})
    hub = app.extensions['model_registry'].owner(PADDLE_MODEL)
    client = app.test_client()
    try:
        assert client.get('/api/status').json['paddle']['loaded'] is None
        assert engines == []
        assert client.post('/api/chat', json={'model': PADDLE_MODEL}).status_code == 400
        assert engines == []
        payload = {
            'model': PADDLE_MODEL,
            'messages': [
                {
                    'role': 'user',
                    'content': [
                        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,eA=='}},
                        {'type': 'text', 'text': 'Formula Recognition:'},
                    ],
                }
            ],
        }
        result = client.post('/v1/chat/completions', json=payload)
        assert result.status_code == 200 and result.json['choices'][0]['message']['content'] == 'x=1'
        method, path, body = engines[0].connection.request.call_args.args
        assert (method, path, json.loads(body)) == ('POST', '/v1/chat/completions', payload)
        status = client.get('/api/status').json['paddle']
        assert status['loaded'] == PADDLE_MODEL
        assert 0 < status['idle_seconds_remaining'] <= 300
        assert client.post('/api/unload', json={'model': PADDLE_MODEL, 'wait': True}).status_code == 200
        assert not engines[0].running
    finally:
        hub.close()


def test_native_paddle_command_preserves_isolated_interpreter_and_batch_settings():
    python = '/tmp/paddle-env/bin/python'
    command = native_paddle_command(
        PADDLE_MODEL, 40001, python=python, settings={'max_num_seqs': 4, 'enforce_eager': True}
    )
    assert command[0] == python and command[1].endswith('paddle_worker.py')
    assert command[2:4] == ['serve', PADDLE_MODEL]
    for key, value in (
        ('--host', '127.0.0.1'),
        ('--port', '40001'),
        ('--dtype', 'half'),
        ('--max-num-seqs', '4'),
    ):
        assert command[command.index(key) + 1] == value
    assert '--enforce-eager' in command


def test_generation_process_stops_vllm_worker_group(monkeypatch):
    @contextmanager
    def bind(address):
        yield Mock(getsockname=lambda: ('127.0.0.1', 40001))

    process = Mock(pid=1234)
    process.poll.return_value = None
    launch = Mock(return_value=process)
    connection = Mock()
    connection.getresponse.return_value = Response(json.dumps({'data': [{'id': PADDLE_MODEL}]}).encode())
    killpg = Mock()
    monkeypatch.setattr('hub_runtime.generation.socket.create_server', bind)
    monkeypatch.setattr('hub_runtime.generation.HTTPConnection', Mock(return_value=connection))
    monkeypatch.setattr('hub_runtime.generation.subprocess.Popen', launch)
    monkeypatch.setattr('hub_runtime.generation.os.killpg', killpg)
    spec = ModelSpec(PADDLE_MODEL, 'rocm', 'vllm', 'python', None, None, True)
    engine = GenerationProcess(
        spec,
        lambda model, port: ['python', model, str(port)],
        label='Paddle',
        startup_timeout=2,
        process_group=True,
    )
    assert launch.call_args.kwargs['start_new_session'] is True
    engine.close()
    assert killpg.call_args_list == [call(1234, signal.SIGTERM), call(1234, signal.SIGKILL)]
    process.terminate.assert_not_called()


@pytest.fixture
def paddle_install(tmp_path, monkeypatch):
    root = tmp_path / 'project with spaces'
    scripts = root / 'scripts'
    scripts.mkdir(parents=True)
    script = scripts / 'install-paddle-rocm.sh'
    shutil.copy(Path(__file__).resolve().parents[1] / 'scripts' / script.name, script)
    uv = tmp_path / 'uv'
    uv.write_text(
        '#!/bin/bash\n'
        'echo "$@" >> "$LOG"\n'
        'if [[ "$1" == venv ]]; then\n'
        '  mkdir -p "${!#}/bin"\n'
        '  touch "${!#}/pyvenv.cfg"\n'
        '  cp "$0" "${!#}/bin/python"\n'
        'fi\n'
    )
    uv.chmod(0o755)
    log = tmp_path / 'uv.log'
    requirements = tmp_path / 'gpu packages.txt'
    requirements.write_text('vllm\ntorch\n')
    monkeypatch.setenv('LOG', str(log))
    monkeypatch.setenv('PATH', f'{tmp_path}{os.pathsep}{os.environ["PATH"]}')

    def run(*args):
        return subprocess.run([script, *args], cwd=tmp_path, text=True, capture_output=True)

    return run, requirements, root / '.venv-paddle-rocm', log


@pytest.mark.parametrize('bad_input', ['missing', 'empty', 'linked', 'existing', 'sdk'])
def test_paddle_installer_refuses_unsafe_input_before_uv(paddle_install, monkeypatch, bad_input):
    run, requirements, venv, log = paddle_install
    if bad_input == 'empty':
        requirements.write_text('')
    elif bad_input == 'linked':
        venv.symlink_to(requirements.parent, target_is_directory=True)
    elif bad_input == 'existing':
        venv.mkdir()
    elif bad_input == 'sdk':
        monkeypatch.setenv('RYZEN_AI_INSTALLATION_PATH', str(venv / 'sdk'))
    result = run() if bad_input == 'missing' else run(requirements)
    assert result.returncode != 0 and result.stderr
    assert not log.exists()


def test_paddle_installer_checks_rocm_and_reuses_owned_environment(paddle_install):
    run, requirements, venv, log = paddle_install
    for _ in range(2):
        result = run(requirements, 'python3')
        assert result.returncode == 0, result.stderr
    calls = log.read_text().splitlines()
    assert calls.count(f'venv --no-project --python python3 {venv}') == 1
    assert calls.count(f'pip install --python {venv}/bin/python -r {requirements}') == 2
    assert calls.count(f'pip check --python {venv}/bin/python') == 2
    assert calls.count(f'{venv.parent}/hub_runtime/paddle_worker.py --check') == 2
