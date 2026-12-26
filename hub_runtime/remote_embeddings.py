"""Remote-first routing for a compatible embedding profile, with a cached probe."""

import base64
import os
import subprocess
import threading
import time
from urllib.parse import urlencode

import numpy as np

from .contracts import CONTRACT, DIMENSIONS, MODEL
from .http_backend import Endpoint, UpstreamError


def active_wifi():
    result = subprocess.run(
        ['nmcli', '-t', '--escape', 'no', '-f', 'ACTIVE,SSID', 'device', 'wifi', 'list', '--rescan', 'no'],
        capture_output=True,
        text=True,
        timeout=1,
        check=True,
        env={**os.environ, 'LC_ALL': 'C'},
    )
    return {line[4:] for line in result.stdout.splitlines() if line.startswith('yes:')}


class RemoteEmbeddings:
    def __init__(
        self,
        local,
        endpoint,
        profile,
        *,
        ssid=None,
        probe_seconds=15,
        health_timeout=1,
        request_timeout=8,
        network=active_wifi,
    ):
        if not (0 < probe_seconds <= 3600 and 0 < health_timeout <= 10 and 0 < request_timeout <= 600):
            raise ValueError('Invalid remote probe interval or HTTP timeout')
        self.local = local
        self.endpoint = endpoint
        self.profile = profile
        self.seq = local.catalog()[profile].seq
        self.ssid = ssid
        self.probe_seconds = probe_seconds
        self.health_timeout = health_timeout
        self.request_timeout = request_timeout
        self.network = network
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._first = threading.Event()
        self._ready_until = 0
        self._generation = 0
        self._error = None
        self._health = None
        self._thread = threading.Thread(target=self._monitor, daemon=True, name='embedding-remote-probe')
        self._thread.start()

    @classmethod
    def from_settings(cls, local, settings):
        url = settings.get('url', os.getenv('MODEL_HUB_REMOTE_EMBED_URL'))
        if not url:
            return None
        profile = settings.get('profile', os.getenv('MODEL_HUB_REMOTE_EMBED_MODEL', 'bge-m3:cls1024'))
        if profile not in local.catalog():
            raise ValueError(f'remote_embeddings.profile is unsupported: {profile}')

        def interval(key, legacy, default):
            return float(settings[key] if key in settings else os.getenv(legacy, default))

        return cls(
            local,
            Endpoint(url, settings.get('token', os.getenv('MODEL_HUB_REMOTE_EMBED_TOKEN'))),
            profile,
            ssid=settings.get('wifi_ssid', os.getenv('MODEL_HUB_REMOTE_WIFI_SSID')),
            probe_seconds=interval('probe_seconds', 'MODEL_HUB_REMOTE_PROBE_SECONDS', '15'),
            health_timeout=interval('health_timeout', 'MODEL_HUB_REMOTE_HEALTH_TIMEOUT', '1'),
            request_timeout=interval('request_timeout', 'MODEL_HUB_REMOTE_REQUEST_TIMEOUT', '8'),
        )

    def close(self):
        self._stop.set()
        self._first.set()

    def _monitor(self):
        while not self._stop.is_set():
            if self.local.idle():
                self._probe()
            self._first.set()
            self._stop.wait(self.probe_seconds)

    def _probe(self):
        with self._lock:
            generation = self._generation
        try:
            if self.ssid and self.ssid not in self.network():
                raise ValueError(f'Wi-Fi SSID {self.ssid!r} is not active')
            query = urlencode({'accept_cold': '1', 'model': self.profile})
            data = self.endpoint.json(
                f'/v1/embeddings/health?{query}', timeout=self.health_timeout, max_bytes=65536
            )
            if (
                data.get('status') != 'ok'
                or data.get('model') != MODEL
                or data.get('variant') != self.profile
                or data.get('max_tokens') != self.seq
                or data.get('dimensions') != DIMENSIONS
                or data.get('contract') != CONTRACT
            ):
                raise ValueError(f'Remote health does not confirm {self.profile} / {CONTRACT}')
            error = None
        except (ValueError, UpstreamError, OSError, subprocess.SubprocessError) as exc:
            data, error = None, str(exc)
        with self._lock:
            if generation == self._generation:
                self._health = data
                self._error = error
                self._ready_until = (
                    time.monotonic() + self.probe_seconds + self.health_timeout + 1 if data else 0
                )

    def snapshot(self):
        idle = self.local.idle()
        with self._lock:
            ready = idle and time.monotonic() < self._ready_until
            if not idle:
                state = 'local'
            elif ready:
                state = 'remote_ready'
            else:
                state = 'remote_unavailable' if self._first.is_set() else 'probing'
            return {
                'model': self.profile,
                'state': state,
                'last_error': self._error,
                'health': dict(self._health) if ready else None,
            }

    def use_remote(self, name):
        if name != self.profile or not self.local.idle():
            return False
        # A cold request can share the startup probe. All hot requests use cached state.
        self._first.wait(self.health_timeout + (1 if self.ssid else 0) + 0.1)
        return self.snapshot()['state'] == 'remote_ready'

    def fail(self, exc):
        with self._lock:
            self._generation += 1
            self._ready_until = 0
            self._health = None
            self._error = str(exc)

    def _inference_timeout(self):
        with self._lock:
            cold = self._health is not None and self._health.get('state') in ('idle', 'loading')
        return max(60, self.request_timeout) if cold else self.request_timeout

    def encode(self, texts):
        response = self.endpoint.json(
            '/v1/embeddings',
            {
                'model': self.profile,
                'input': texts,
                'encoding_format': 'base64',
            },
            timeout=self._inference_timeout(),
        )
        try:
            rows = response['data']
            if response['variant'] != self.profile or len(rows) != len(texts):
                raise ValueError('unexpected model variant or result count')
            vectors = []
            for index, row in enumerate(rows):
                if type(row['index']) is not int or row['index'] != index:
                    raise ValueError('unexpected result index')
                vector = np.frombuffer(base64.b64decode(row['embedding'], validate=True), dtype='<f4')
                if vector.shape != (DIMENSIONS,) or not np.isclose(np.linalg.norm(vector), 1, atol=0.005):
                    raise ValueError('expected a normalized 1024-dimensional vector')
                vectors.append(vector)
            used = response['usage']['prompt_tokens']
            if type(used) is not int or not 2 * len(texts) <= used <= self.seq * len(texts):
                raise ValueError('invalid token count')
            return vectors, used
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise UpstreamError(503, f'Invalid remote embedding result: {exc}') from exc

    def tokenize(self, texts):
        data = self.endpoint.json(
            '/api/tokenize',
            {'model': self.profile, 'input': texts},
            timeout=self._inference_timeout(),
            max_bytes=65536,
        )
        counts = data.get('token_counts')
        if (
            data.get('max_tokens') != self.seq
            or data.get('includes_special_tokens') is not True
            or data.get('truncation') is not False
            or not isinstance(counts, list)
            or len(counts) != len(texts)
            or any(type(n) is not int or n < 2 for n in counts)
        ):
            raise UpstreamError(503, 'Invalid remote tokenization result')
        return counts, self.seq
