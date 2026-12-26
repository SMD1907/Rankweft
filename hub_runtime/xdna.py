"""Exclusive IPC session for the Rust BGE-M3 worker on AMD Strix Point."""

import hashlib
import os
import select
import struct
import subprocess
import time
from contextlib import suppress
from pathlib import Path

import numpy as np

from .contracts import DIMENSIONS
from .embedding_manager import XDNA_RUNNER
from .embeddings import BgeM3
from .xdna_plans import (
    LIMIT,
    RESIDENT_ENV,
    RESIDENT_PROVIDER,
    WIRE_ROUTES,
    counter_names,
    expected_route,
    has_short_plans,
    warmup_lengths,
)
from .xdna_resident import verify_resident
from .xdna_tokenizer import FrozenTokenizer

STATS = struct.Struct('<QQ')
STATS_WITH_ROUTE = struct.Struct('<QQi')
RESPONSE_BYTES = STATS.size + 4 * DIMENSIONS


def verify_weights(root, profile):
    expected = (profile / 'weights.sha256').read_text(encoding='ascii').strip()
    with (root / 'onnx/model.onnx_data').open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if expected != actual:
        raise RuntimeError('XDNA profile does not match model.onnx_data (SHA-256)')
    return actual


def read_exact(fd, size, timeout):
    deadline = time.monotonic() + timeout
    data = bytearray()
    while len(data) < size:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
            raise TimeoutError('XDNA worker response timed out')
        block = os.read(fd, size - len(data))
        if not block:
            raise RuntimeError('XDNA worker closed its output')
        data.extend(block)
    return data


def unpack_response(frame, header=STATS):
    result = np.frombuffer(frame, dtype='<f4', offset=header.size)
    if result.size != DIMENSIONS or not np.isclose(np.linalg.norm(result), 1.0, atol=1e-4):
        raise RuntimeError('Invalid XDNA CLS vector')
    return result


def npu_time(pid):
    # Count each DRM client once even if XRT duplicated its file descriptor.
    clients = {}
    for entry in Path(f'/proc/{pid}/fdinfo').iterdir():
        try:
            fields = dict(line.split(':', 1) for line in entry.read_text().splitlines() if ':' in line)
        except FileNotFoundError:
            continue
        if 'drm-engine-npu' in fields:
            busy, unit = fields['drm-engine-npu'].split()
            if unit == 'ns':
                clients[fields['drm-client-id']] = int(busy)
    return sum(clients.values())


class Worker:
    """A failed request invalidates the process. Never replay a request on another backend."""

    def __init__(self, root, profile, *, env=None):
        self.prep_ns = self.dispatch_ns = 0
        self.short = has_short_plans(profile)
        self.warmed = {}
        digest = verify_weights(root, profile)
        env = dict(os.environ if env is None else env)
        self.resident = bool(env.get(RESIDENT_ENV))
        self.counts = dict.fromkeys(counter_names(self.short, self.resident), 0)
        self.header = STATS_WITH_ROUTE if self.short or self.resident else STATS
        if self.resident:
            source = Path(env[RESIDENT_ENV]).expanduser().resolve()
            verify_resident(source, profile, digest)
            env[RESIDENT_ENV] = str(source)
        self.process = subprocess.Popen(
            [XDNA_RUNNER, root / 'onnx/model.onnx_data', profile],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=profile,
            env=env,
        )
        try:
            magic = (b'RWR' if self.resident else b'RWD') + (b'4' if self.short else b'1')
            if read_exact(self.process.stdout.fileno(), 4, 120) != magic:
                raise RuntimeError('Wrong XDNA worker protocol')
            for n in warmup_lengths(self.short, self.resident):
                before = npu_time(self.process.pid)
                _, _, route = self._send([0] + [42] * (n - 2) + [2])
                delta = npu_time(self.process.pid) - before
                if delta <= 0:
                    raise RuntimeError(f'No AMD NPU activity during {route} warmup')
                self.warmed[route] = delta
        except BaseException:
            self.close()
            raise

    def _send(self, ids):
        self.process.stdin.write(struct.pack(f'<{len(ids) + 1}I', len(ids), *ids))
        self.process.stdin.flush()
        size = self.header.size + 4 * DIMENSIONS
        frame = read_exact(self.process.stdout.fileno(), size, 30)
        stats = self.header.unpack_from(frame)
        route = expected_route(len(ids), self.short, self.resident)
        if self.header is STATS_WITH_ROUTE and stats[2] != WIRE_ROUTES.index(route):
            raise RuntimeError(f'Unexpected XDNA plan for {len(ids)} tokens')
        return unpack_response(frame, self.header), stats[:2], route

    @property
    def full(self):
        return self.counts['full']

    @property
    def masked(self):
        return self.counts['masked']

    def run(self, ids):
        if (
            not 2 <= len(ids) <= LIMIT
            or ids[0] != 0
            or ids[-1] != 2
            or any(t < 0 or t >= 250002 for t in ids)
        ):
            raise ValueError('Expected XLM-R input IDs with boundary tokens')
        if self.process.poll() is not None:
            raise RuntimeError('XDNA worker exited')
        try:
            vector, (prep, dispatch), route = self._send(ids)
        except Exception:
            self.close()
            raise
        self.prep_ns += prep
        self.dispatch_ns += dispatch
        self.counts[route] += 1
        return vector

    def close(self):
        with suppress(BrokenPipeError):
            self.process.stdin.close()
        self.process.stdout.close()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


class XdnaBgeM3(BgeM3):
    """Reuse the Hub's admission, tokenizer, coalescing and queue for static plans."""

    @property
    def alive(self):
        return self.session.process.poll() is None

    def _load_tokenizer(self, graph):
        return FrozenTokenizer(self.root, Path(graph).parent)

    def _start_backend(self, graph, token_limit, settings):
        if self.backend != 'npu' or token_limit != LIMIT:
            raise ValueError('Dynamic Dispatch requires the cls1024 NPU profile')
        self.model_file = Path(graph)
        self.max_tokens = self.static_seq = LIMIT
        self.max_batch = self.static_batch = 1
        self.session = Worker(self.root, self.model_file.parent)
        self.providers = ['AMD Dynamic Dispatch']
        count, unit = 264, 'encoder operations'
        if self.session.resident:
            self.providers.append(RESIDENT_PROVIDER)
            # Fusion changes the operation count. Both programs run all blocks.
            count, unit = 24, 'encoder blocks'
        self.npu_assignment = {'npu': count, 'cpu': 0, 'other': {}, 'total': count, 'unit': unit}

    def _serve_batches(self):
        try:
            super()._serve_batches()
        finally:
            self.session.close()

    def _run_batch(self, rows):
        (ids,) = rows
        return self.session.run(ids)[None, :]

    def status(self):
        return dict(
            super().status(),
            precision='BF16/BFP16',
            npu_warmup_ns=self.session.warmed,
            xdna={
                **self.session.counts,
                'prepare_ms': self.session.prep_ns / 1e6,
                'dispatch_ms': self.session.dispatch_ns / 1e6,
            },
        )
