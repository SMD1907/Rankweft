"""Conservative low-allocation ONNX backend. No unverified NPU speed claims.

Preserves CLS pooling and L2 normalization of the original engine. Reuses
static-shape CPU input arrays for each sequential ORT run, and optionally
uses ORT I/O binding. A faster 128/256-token or batch-4/8 NPU graph can be
selected separately; merely changing Python does not alter an ONNX shape.
"""

from __future__ import annotations

import os

import numpy as np

from .contracts import DIMENSIONS, InputTooLong
from .embeddings import BgeM3, normalized_cls


class OptimizedBgeM3(BgeM3):
    def _run_batch(self, rows):
        if not rows:
            return np.empty((0, DIMENSIONS), dtype=np.float32)
        # Dynamic ONNX shapes use the upstream safe vectorized implementation.
        if not getattr(self, 'static_seq', None) or not getattr(self, 'inputs', None):
            return super()._run_batch(rows)
        logical = len(rows)
        physical = self.static_batch or logical
        if logical > physical:
            raise ValueError('ONNX batch capacity exceeded')
        length = self.static_seq
        key = (physical, length)
        if getattr(self, '_buffers_shape', None) != key:
            # Worker owns these arrays; at initialization warmup is synchronous.
            self._buffers_shape = key
            self._feed = {}
            for inp in self.inputs:
                dtype = np.int32 if inp.type == 'tensor(int32)' else np.int64
                self._feed[inp.name] = np.zeros(key, dtype=dtype)
            if 'position_ids' in self._feed:
                dtype = self._feed['position_ids'].dtype
                self._positions = np.arange(2, length + 2, dtype=dtype)
            self._io = None
        ids = self._feed['input_ids']
        mask = self._feed['attention_mask']
        ids.fill(1)
        mask.fill(0)
        for i, tokens in enumerate(rows):
            if len(tokens) > length:
                raise InputTooLong(f'Input is {len(tokens)} tokens; ONNX length {length}')
            ids[i, : len(tokens)] = tokens
            mask[i, : len(tokens)] = 1
        if 'position_ids' in self._feed:
            # XLM-R: padding positions 1; valid token positions start at 2.
            pos = self._feed['position_ids']
            pos.fill(1)
            # Only assign active spans, avoid 512-element cumsum per row.
            for i, tokens in enumerate(rows):
                pos[i, : len(tokens)] = self._positions[: len(tokens)]
        if os.environ.get('MODEL_HUB_IO_BINDING', '0') == '1':
            if self._io is None:
                self._io = self.session.io_binding()
                for name, matrix in self._feed.items():
                    self._io.bind_cpu_input(name, matrix)
                self._io.bind_output(self.output, 'cpu')
            self.session.run_with_iobinding(self._io)
            result = self._io.copy_outputs_to_cpu()[0]
        else:
            result = self.session.run([self.output], self._feed)[0]
        return normalized_cls(result, physical, logical)
