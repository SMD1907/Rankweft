"""Unit tests for static batch masking, unchanged embedding normalization."""

from types import SimpleNamespace

import numpy as np
import pytest

from hub_runtime.embeddings import BgeM3
from hub_runtime.optimized import OptimizedBgeM3


class Session:
    def __init__(self):
        self.shapes = []

    def run(self, outputs, feed):
        self.shapes.append(feed['input_ids'].shape)
        output = np.ones((4, 1024), dtype=np.float32)
        output[:, 0] = feed['input_ids'].sum(axis=1) * 0.001
        return [output]


@pytest.mark.parametrize('optimized', [False, True])
def test_static_batch4_pads_unused_rows_and_preserves_order(optimized):
    cls = OptimizedBgeM3 if optimized else BgeM3
    model = object.__new__(cls)
    model.static_batch = 4
    model.static_seq = 128
    model.max_tokens = 128
    model.output = 'embedding'
    model.session = Session()
    model.inputs = [
        SimpleNamespace(name=k, type='tensor(int64)') for k in ('input_ids', 'attention_mask', 'position_ids')
    ]
    result = model._run_batch([[0, 42, 2], [0, 43, 2]])
    assert model.session.shapes == [(4, 128)]
    assert result.shape == (2, 1024)
    assert np.allclose(np.linalg.norm(result, axis=1), 1.0)
    assert result[0, 0] != result[1, 0]
    assert model._run_batch([[0, 42, 2]]).shape == (1, 1024)


def test_optimized_reuses_numpy_input_arrays():
    m = object.__new__(OptimizedBgeM3)
    m.static_batch, m.static_seq = 4, 128
    m.inputs = [
        SimpleNamespace(name=k, type='tensor(int64)') for k in ('input_ids', 'attention_mask', 'position_ids')
    ]
    m.output = 'embedding'
    m.session = Session()
    m._run_batch([[0, 42, 2]])
    before = id(m._feed['input_ids'])
    m._run_batch([[0, 43, 2]])
    assert id(m._feed['input_ids']) == before
