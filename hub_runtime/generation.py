"""Lifecycle of a local HTTP server for a generation model."""

import json
import os
import signal
import socket
import subprocess
import time
from http.client import HTTPConnection, HTTPException

from .manager import ModelManager


class GenerationProcess:
    def __init__(self, spec, command, *, label, startup_timeout, process_group=False):
        self.model = spec.name
        self.backend = spec.backend
        self.engine = spec.engine
        self.process_group = process_group
        with socket.create_server(('127.0.0.1', 0)) as bound:
            self.port = bound.getsockname()[1]
        env = os.environ.copy()
        if 'MODEL_HUB_ORIGINAL_LD_LIBRARY_PATH' in env:
            original = env.pop('MODEL_HUB_ORIGINAL_LD_LIBRARY_PATH')
            env.pop('LD_LIBRARY_PATH', None)
            if original:
                env['LD_LIBRARY_PATH'] = original
        deadline = time.monotonic() + startup_timeout
        options = {'start_new_session': True} if process_group else {}
        self.process = subprocess.Popen(command(self.model, self.port), env=env, **options)
        try:
            while time.monotonic() < deadline:
                if (code := self.process.poll()) is not None:
                    raise RuntimeError(f'{label} exited with code {code}; check Model Hub logs')
                connection = HTTPConnection('127.0.0.1', self.port, timeout=1)
                try:
                    connection.request('GET', '/v1/models')
                    with connection.getresponse() as response:
                        if (
                            response.status == 200
                            and any(item['id'] == self.model for item in json.load(response)['data'])
                            and self.process.poll() is None
                        ):
                            return
                except (OSError, HTTPException, ValueError, KeyError, TypeError):
                    pass
                finally:
                    connection.close()
                time.sleep(0.2)
            raise TimeoutError(
                f'{label} did not start {self.model} within {startup_timeout:g} seconds; check Model Hub logs'
            )
        except BaseException:
            self.close()
            raise

    def status(self):
        return {
            'model': self.model,
            'backend': self.backend,
            'engine': self.engine,
            'pid': self.process.pid,
            'running': self.process.poll() is None,
        }

    def close(self, wait=True):
        if self.process_group:
            self._signal_group(signal.SIGTERM)
        elif self.process.poll() is None:
            self.process.terminate()
        else:
            return
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            if self.process_group:
                self._signal_group(signal.SIGKILL)
            else:
                self.process.kill()
            self.process.wait()
        else:
            if self.process_group:
                self._signal_group(signal.SIGKILL)

    def _signal_group(self, signum):
        try:
            os.killpg(self.process.pid, signum)
        except ProcessLookupError:
            pass

    def connect(self):
        return HTTPConnection('127.0.0.1', self.port, timeout=120)


class GenerationHub(ModelManager):
    paths = ('/api/chat', '/api/generate', '/v1/chat/completions', '/v1/completions')

    def _is_ready(self):
        return self._engine is not None and self._engine.status()['running']
