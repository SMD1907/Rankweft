"""Fast, bounded local BGE-M3 dense-embedding inference (no RAG or database).

Features: dynamic ONNX batching, padding by length, cross-request micro-batching,
backpressure, de-duplication/in-flight coalescing and a small RAM vector cache.
Each NPU backend verifies actual device execution during warmup.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import Future
from pathlib import Path

import numpy as np

from .contracts import DIMENSIONS, MODEL, Busy, InputTooLong
from .embedding_backends import _env_int, open_backend, option

MAX_TOKENS = 8192


def normalized_cls(result, physical, count):
    """Accept [B,S,D] and [B,D] exports. Never normalize unused padding rows."""
    value = np.asarray(result, dtype=np.float32)
    if value.ndim == 3:  # last_hidden_state: CLS pool, as in FlagEmbedding BGE-M3.
        value = value[:, 0, :]
    if value.shape != (physical, DIMENSIONS):
        raise RuntimeError(f'BGE-M3 returned {value.shape}; expected ({physical},1024)')
    value = value[:count]
    lengths = np.linalg.norm(value, axis=1, keepdims=True)
    if not np.isfinite(value).all() or not np.isfinite(lengths).all() or np.any(lengths < 1e-12):
        raise RuntimeError('Invalid model output: NaNs, infs or zero vector')
    return np.ascontiguousarray(value / lengths, dtype=np.float32)


def _key(text: str):
    return hashlib.blake2b(text.encode('utf-8'), digest_size=20).digest()


class BgeM3:
    """One backend and one batch worker shared by concurrent HTTP requests."""

    default_tokens = 512
    max_static_batch = 32

    def __init__(self, root: Path, backend='cpu', graph=None, token_limit=None, settings=None):
        self.root = Path(root).expanduser().resolve()
        self.backend = backend
        print(f'[embeddings] loading tokenizer from {self.root}', flush=True)
        self.tokenizer = self._load_tokenizer(graph)
        print('[embeddings] tokenizer ready', flush=True)
        self.tokenizer.padding_side = 'right'
        if self.tokenizer.pad_token_id != 1:
            raise RuntimeError('Expected XLM-R/BGE-M3 padding token ID 1')
        settings = settings or {}
        self.cuda_precision = settings.get('cuda_precision', 'fp32') if backend == 'cuda' else None

        self.max_batch = option(settings, 'batch_size', 16)
        self.max_batch_tokens = option(settings, 'batch_tokens', 8192)
        self.batch_wait_ms = option(settings, 'batch_wait_ms', 3)
        self.cache_size = option(settings, 'ram_cache', 1024)
        self.max_pending = option(settings, 'max_pending', 4096)
        # Reject conflicting settings BEFORE expensive NPU compilation, not
        # minutes later after the session is already created.
        if token_limit is not None:
            if not 8 <= token_limit <= MAX_TOKENS:
                raise ValueError('Invalid profile context length')
            if 'EMBEDDING_MAX_TOKENS' in os.environ:
                configured = _env_int('EMBEDDING_MAX_TOKENS', token_limit, 8, MAX_TOKENS)
                if configured < token_limit:
                    raise RuntimeError(
                        f'This profile requires {token_limit} tokens but '
                        f'EMBEDDING_MAX_TOKENS={configured}. Unset it.'
                    )
        self.npu_assignment = None
        self._cache = OrderedDict()  # digest -> (float32[1024], token_count)
        self._pending = {}  # digest -> Future[(vector, token_count)]
        self._jobs = deque()  # (digest, token IDs, Future)
        self._cond = threading.Condition()
        self._closing = False
        self._metrics = {'runs': 0, 'vectors': 0, 'batched_tokens': 0, 'compute_ms': 0.0, 'cache_hits': 0}

        self._start_backend(graph, token_limit, settings)
        print(f'[embeddings] inference ready (backend={backend}, max_tokens={self.max_tokens})', flush=True)
        self._worker = threading.Thread(target=self._serve_batches, name='bge-m3-batcher', daemon=True)
        self._worker.start()

    def _load_tokenizer(self, graph):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(self.root), local_files_only=True, use_fast=True)

    def _start_backend(self, graph, token_limit, settings):
        with open_backend(self.backend, self.root, graph, settings) as runtime:
            self.session = runtime.session
            self.model_file = runtime.graph
            self._configure_shape(token_limit)
            ids = (
                [0, 42, 2]
                if self.backend == 'npu'
                else self.tokenizer.encode('Проверка BGE-M3', add_special_tokens=True)
            )
            self.providers, self.npu_assignment = runtime.warmup(lambda: self._run_batch([ids]))

    def _configure_shape(self, token_limit):
        self.inputs = self.session.get_inputs()
        names = {inp.name for inp in self.inputs}
        if not {'input_ids', 'attention_mask'} <= names or not names <= {
            'input_ids',
            'attention_mask',
            'position_ids',
            'token_type_ids',
        }:
            raise RuntimeError(f'Unexpected BGE-M3 ONNX inputs: {names}')
        if any(
            len(inp.shape) != 2 or inp.type not in ('tensor(int32)', 'tensor(int64)') for inp in self.inputs
        ):
            raise RuntimeError('BGE-M3 must have rank-2 int32/int64 inputs')
        self.static_batch = self.inputs[0].shape[0] if isinstance(self.inputs[0].shape[0], int) else None
        self.static_seq = self.inputs[0].shape[1] if isinstance(self.inputs[0].shape[1], int) else None
        if any(inp.shape != self.inputs[0].shape for inp in self.inputs):
            raise RuntimeError('BGE-M3 inputs have incompatible shapes')
        if self.static_batch is not None:
            if not 1 <= self.static_batch <= self.max_static_batch:
                raise RuntimeError('Invalid static ONNX batch size: ' + str(self.static_batch))
            self.max_batch = self.static_batch
        # A model profile sets its own context ceiling rather than mutating the
        # global environment (which would incorrectly affect the next profile).
        configured_limit = _env_int(
            'EMBEDDING_MAX_TOKENS',
            token_limit if token_limit is not None else self.default_tokens,
            8,
            MAX_TOKENS,
        )
        self.max_tokens = min(configured_limit, self.static_seq or MAX_TOKENS)
        if token_limit is not None:
            self.max_tokens = min(self.max_tokens, token_limit)
        if token_limit is not None and self.static_seq is not None and self.static_seq < token_limit:
            raise RuntimeError(
                f'Profile requires {token_limit} tokens but the ONNX graph has '
                f'a fixed sequence length of {self.static_seq}. Wrong graph?'
            )
        if self.backend == 'npu':
            if not self.static_batch or not self.static_seq:
                raise RuntimeError('NPU graph must have static [batch, sequence_length] inputs')
        self.output = self.session.get_outputs()[0].name

    def _batch_length(self, longest):
        return self.static_seq or min(self.max_tokens, (longest + 7) // 8 * 8)

    def _run_batch(self, rows):
        count = len(rows)
        if not count:
            return np.empty((0, DIMENSIONS), dtype=np.float32)
        length = self._batch_length(max(map(len, rows)))
        physical = self.static_batch or count
        if count > physical:
            raise ValueError('Input exceeds ONNX batch capacity')
        ids = np.full((physical, length), 1, dtype=np.int64)
        mask = np.zeros((physical, length), dtype=np.int64)
        for i, row in enumerate(rows):
            if len(row) > length:
                raise InputTooLong(f'Input is {len(row)} tokens; ONNX length {length}')
            ids[i, : len(row)] = row
            mask[i, : len(row)] = 1
        feed = {}
        for inp in self.inputs:
            if inp.name == 'input_ids':
                array = ids
            elif inp.name == 'attention_mask':
                array = mask
            elif inp.name == 'token_type_ids':
                array = np.zeros_like(ids)
            else:  # XLM-R pads at 1 and starts position IDs at 2.
                array = np.cumsum(mask, axis=1) * mask + 1
            feed[inp.name] = array.astype(np.int32 if inp.type == 'tensor(int32)' else np.int64, copy=False)
        return normalized_cls(self.session.run([self.output], feed)[0], physical, count)

    def _serve_batches(self):
        """Collect waiting requests for a few milliseconds then run length-grouped batches."""
        while True:
            with self._cond:
                while not self._jobs:
                    # A tokenizer may be working on an accepted request. Do not
                    # exit until its pending future has been queued or rejected.
                    if self._closing and not self._pending:
                        return
                    self._cond.wait()
                until = time.perf_counter() + self.batch_wait_ms / 1000.0
                while self.max_batch > 1 and not self._closing and len(self._jobs) < self.max_batch:
                    remaining = until - time.perf_counter()
                    if remaining <= 0:
                        break
                    self._cond.wait(timeout=remaining)
                jobs = [self._jobs.popleft() for _ in range(min(len(self._jobs), self.max_batch * 4))]
            jobs.sort(key=lambda x: len(x[1]))
            start = 0
            while start < len(jobs):
                end = start
                while end < len(jobs) and end - start < self.max_batch:
                    length = self._batch_length(len(jobs[end][1]))
                    # Count padded tokens, not just useful tokens: important on long texts.
                    if end > start and (end - start + 1) * length > self.max_batch_tokens:
                        break
                    end += 1
                group = jobs[start:end]
                t0 = time.perf_counter()
                try:
                    result = self._run_batch([item[1] for item in group])
                    err = None
                except Exception as exc:
                    result, err = None, exc
                duration = (time.perf_counter() - t0) * 1000
                with self._cond:
                    self._metrics['runs'] += 1
                    self._metrics['compute_ms'] += duration
                    if err is None:
                        self._metrics['vectors'] += len(group)
                        self._metrics['batched_tokens'] += len(group) * (
                            self._batch_length(len(group[-1][1]))
                        )
                    for index, (digest, token_ids, future) in enumerate(group):
                        self._pending.pop(digest, None)
                        if err is None:
                            payload = (result[index], len(token_ids))
                            if self.cache_size:
                                self._cache[digest] = payload
                                self._cache.move_to_end(digest)
                                if len(self._cache) > self.cache_size:
                                    self._cache.popitem(last=False)
                            future.set_result(payload)
                        else:
                            future.set_exception(err)
                start = end

    def encode(self, texts):
        """Request-order-preserving vectors, usage. Merges duplicates across HTTP calls."""
        if not texts:
            return [], 0
        keys = [_key(text) for text in texts]
        fresh = []
        futures = {}
        with self._cond:
            if self._closing:
                raise Busy('Embedding model is unloading')
            for digest, text in dict(zip(keys, texts, strict=True)).items():
                if digest in self._cache:
                    payload = self._cache[digest]
                    self._cache.move_to_end(digest)
                    self._metrics['cache_hits'] += 1
                    completed = Future()
                    completed.set_result(payload)
                    futures[digest] = completed
                elif digest in self._pending:
                    futures[digest] = self._pending[digest]
                    self._metrics['cache_hits'] += 1
                else:
                    fresh.append((digest, text))
            if len(self._pending) + len(fresh) > self.max_pending:
                raise Busy('Embedding queue is full; retry with a smaller batch')
            for digest, _ in fresh:
                future = Future()
                self._pending[digest] = future
                futures[digest] = future
        if fresh:
            try:
                # Rust fast tokenizer, in batch; no truncation of text without telling caller.
                tokenized = self.tokenizer(
                    [text for _, text in fresh],
                    add_special_tokens=True,
                    padding=False,
                    truncation=False,
                    verbose=False,
                )['input_ids']
                if len(tokenized) != len(fresh):
                    raise RuntimeError('Tokenizer returned the wrong number of rows')
                for index, row in enumerate(tokenized):
                    if not 2 <= len(row) <= self.max_tokens:
                        raise InputTooLong(
                            f'input[{index}] has {len(row)} tokens, '
                            f'maximum={self.max_tokens}; split documents in the RAG controller'
                        )
                with self._cond:
                    self._jobs.extend(
                        (digest, row, futures[digest])
                        for (digest, _), row in zip(fresh, tokenized, strict=True)
                    )
                    self._cond.notify_all()
            except Exception as exc:
                with self._cond:
                    for digest, _ in fresh:
                        self._pending.pop(digest, None)
                        futures[digest].set_exception(exc)
                    self._cond.notify_all()
                raise
        values = [futures[digest].result() for digest in keys]
        return [v.copy() for v, _ in values], sum(tokens for _, tokens in values)

    def status(self):
        with self._cond:
            stats = dict(self._metrics)
            stats.update(
                queued=len(self._jobs),
                in_flight=len(self._pending),
                cached=len(self._cache),
                backend=self.backend,
                providers=self.providers,
                npu_assignment=self.npu_assignment,
                batch_size=self.max_batch,
                max_batch_tokens=self.max_batch_tokens,
                max_tokens=self.max_tokens,
                dimensions=DIMENSIONS,
                model=MODEL,
                closing=self._closing,
            )
            if self.cuda_precision is not None:
                stats['precision'] = self.cuda_precision
        return stats

    def close(self, wait=True):
        # Any accepted requests finish, even if tokenization was still in flight.
        with self._cond:
            self._closing = True
            self._cond.notify_all()
        if wait and threading.current_thread() is not self._worker:
            self._worker.join()
