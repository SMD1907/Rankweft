import io
import json
import signal
import sys
from contextlib import contextmanager
from unittest.mock import Mock, call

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
