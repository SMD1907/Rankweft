"""CPU-only tests for the XRT weight layout."""

import numpy as np
import pytest
from ml_dtypes import bfloat16

from scripts import xdna_pack as xrt


@pytest.mark.parametrize('bad', [b'bad plan', b'0' * 3967])
def test_pack_rejects_modified_plan_before_reading_weights(tmp_path, bad):
    (tmp_path / 'bge_1024_plan.txt').write_bytes(bad)
    with pytest.raises(ValueError, match='plan'):
        xrt.pack(tmp_path / 'missing', tmp_path)
    assert not list(tmp_path.glob('*.bin'))


def test_known_plan_has_all_layer_offsets(tmp_path):
    lines = [
        'M 1024',
        'program 1024',
        'a_size 4194304',
        'b_size 38928384',
        'c_size 17576960',
        'out 0',
        'plan 0 17 65632 18 3 65584 17 65688 262192 17',
    ]
    for i in range(24):
        start = i * 1622016
        lines += [
            f'gemm {i} qkv 1024 3072 0 {start}',
            f'gemm {i} out 1024 1024 1 {start + 393216}',
            f'gemm {i} fc1 1024 4096 1 {start + 532480}',
            f'gemm {i} fc2 4096 1024 1 {start + 1089536}',
        ]
    lines.append('first_norm 4608')
    for i in range(24):
        start = 9216 + 13824 * i
        lines.append(f'vectors {i} {start} {start + 4608} {start + 9216}')
    (tmp_path / 'bge_1024_plan.txt').write_bytes(('\n'.join(lines) + '\n').encode())
    fields, products, vectors = xrt._read_plan(tmp_path)
    assert fields['b_size'][0] * 9 == 350355456
    assert fields['c_size'][0] * 2 == 35153920
    assert len(products) == 96 and products[-1] == (23, 'fc2', 4096, 1024, 1, 38395904)
    assert len(vectors) == 24 and vectors[23] == (327168, 331776, 336384)


def test_signed_lanes_round_ties_to_even_and_saturate():
    data = np.array([[1, -1, 0.5, -0.5, 1 / 128, 3 / 128, 1.999, -1.999], [0] * 8], np.float32)
    assert xrt._encode(data).tolist() == [[127, 64, 192, 32, 224, 0, 2, 127, 128], [126] + [0] * 8]


def test_weight_tiles_and_inline_bias_use_independent_offsets():
    weights = ((np.arange(128 * 256).reshape(128, 256) % 17) - 8).astype(np.float32)
    bias = np.arange(256, dtype=np.float32)
    packed = xrt._pack_matrix(weights, bias, True)
    assert packed.shape == (2, 3, 9216)
    assert np.array_equal(packed[:, :2], xrt._pack_matrix(weights, bias, False))
    for k, n in [(0, 0), (7, 8), (31, 16), (63, 127), (64, 128), (79, 159), (127, 255)]:
        group = (n % 128 // 16 * 8 + k % 64 // 8) * 16 + n % 16
        lane = packed[n // 128, k // 64, group * 9 : group * 9 + 9]
        mantissa = int(lane[1:].view(np.int8)[k % 8])
        assert mantissa * 2.0 ** (int(lane[0]) - 133) == weights[k, n]
    np.testing.assert_array_equal(packed[:, 2, :256].view(bfloat16), bias.reshape(2, 128))
    assert not packed[:, 2, 256:].any()


def test_qkv_scale_affects_only_query_and_its_bias():
    def weight(name):
        key = name.removeprefix('encoder.layer.7.')
        role, part = key.rsplit('.', 1)
        if role.endswith('LayerNorm'):
            value = (10 if role.startswith('attention.') else 20) + int(part == 'bias')
            return np.full(1024, value, dtype=np.float32)
        value = {'attention.self.query': 8, 'attention.self.key': 3, 'attention.self.value': 5}[role]
        return np.full((1, 1024) if part == 'weight' else (1024,), value, dtype=np.float32)

    params = np.zeros(9216, dtype=bfloat16)
    matrix, bias = xrt._projection(weight, 7, 'qkv', params, (0, 4096, 7168))
    np.testing.assert_allclose(matrix[0, ::1024], [np.log2(np.e), 3, 5])
    np.testing.assert_array_equal(matrix[0], bias)
    np.testing.assert_array_equal(params[:3072], bias.astype(bfloat16))
    assert params[::1024].tolist()[3:] == [0, 10, 11, 0, 20, 21]


@pytest.mark.parametrize('shape', [(63, 128), (64, 127), (0, 128), (64, 0)])
def test_rejects_incomplete_panels(shape):
    with pytest.raises(ValueError, match='matrix'):
        xrt._pack_matrix(np.ones(shape, np.float32), np.zeros(shape[1], np.float32), True)


def test_round_trip_detects_wrong_values():
    weights = np.ones((64, 128), np.float32)
    with pytest.raises(ValueError, match='precision'):
        xrt._check_roundtrip(weights, xrt._encode(-weights))


@pytest.fixture
def tiny_export(tmp_path, monkeypatch):
    (tmp_path / 'onnx').mkdir()
    (tmp_path / 'onnx/model.onnx_data').write_bytes(b'original')
    fields = {'c_size': [2048], 'b_size': [2048], 'first_norm': [1024], 'plan': list(range(10))}
    products = [(0, 'out', 64, 128, 1, 0)]
    monkeypatch.setattr(xrt, '_read_plan', lambda _: (fields, products, {0: ()}))
    arrays = {
        'encoder.layer.0.attention.output.dense.weight': np.ones((64, 128), np.float32),
        'encoder.layer.0.attention.output.dense.bias': np.zeros(128, np.float32),
    }
    monkeypatch.setattr(xrt, 'read_weights', lambda _: (arrays.__getitem__, [0, 32, 64, 96, 128]))
    return arrays


def test_pack_writes_complete_header_and_never_overwrites(tmp_path, tiny_export):
    assert xrt.pack(tmp_path, tmp_path) == [0, 32, 64, 96, 128]
    params = np.fromfile(tmp_path / 'params.bin', dtype=bfloat16)
    assert params[:32].view('<i4').tolist() == [*range(1, 10), *([0] * 5), 1024, 1024]
    assert not params[32:1024].any() and np.all(params[1024:] == 1)
    blocks = tmp_path / 'blocks.bin'
    assert blocks.stat().st_size == 2048 * 9
    blocks.unlink()
    with pytest.raises(FileExistsError):
        xrt.pack(tmp_path, tmp_path)
    assert not blocks.exists()
    assert params.tobytes() == (tmp_path / 'params.bin').read_bytes()


@pytest.mark.parametrize('kind', ['weight', 'bias'])
def test_non_finite_weights_abort_and_remove_partial_artifacts(tmp_path, tiny_export, kind):
    tiny_export[f'encoder.layer.0.attention.output.dense.{kind}'].flat[-1] = np.nan
    with pytest.raises(ValueError):
        xrt.pack(tmp_path, tmp_path)
    assert not list(tmp_path.glob('*.bin'))


def test_changed_source_invalidates_both_outputs(tmp_path, tiny_export, monkeypatch):
    def changed(_):
        source = tmp_path / 'onnx/model.onnx_data'
        source.rename(tmp_path / 'old-data')
        source.write_bytes(b'changed')
        return tiny_export.__getitem__, []

    monkeypatch.setattr(xrt, 'read_weights', changed)
    with pytest.raises(ValueError, match='changed'):
        xrt.pack(tmp_path, tmp_path)
    assert not list(tmp_path.glob('*.bin'))
