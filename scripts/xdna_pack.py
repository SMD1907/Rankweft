"""Pack original BGE-M3 FP32 tensors for the 1024-row XRT encoder on XDNA2."""

import hashlib
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from scripts.prepare_xdna import read_weights

PLAN_SHA256 = '136652f301b623336965471c6dc14ab26509b99325d6a296c8dd2b38c4d2e71b'
PROJECTIONS = {'out': 'attention.output.dense', 'fc1': 'intermediate.dense', 'fc2': 'output.dense'}
PANEL_BYTES = 128 * 64 // 8 * 9


def _read_plan(stage):
    path = stage / 'bge_1024_plan.txt'
    if path.is_symlink() or not path.is_file() or path.stat().st_size != 3967:
        raise ValueError('Expected the original BGE-M3 XRT plan')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN_SHA256:
        raise ValueError('BGE-M3 XRT plan checksum mismatch')
    fields, products, vectors = {}, [], {}
    for line in raw.decode('ascii').splitlines():
        key, *values = line.split()
        if key == 'gemm':
            layer, op, k, n, bias, start = values
            products.append((int(layer), op, int(k), int(n), int(bias), int(start)))
        elif key == 'vectors':
            vectors[int(values[0])] = tuple(map(int, values[1:]))
        else:
            fields[key] = list(map(int, values))
    return fields, products, vectors


def _encode(panel):
    """Encode each eight values as a shared exponent and eight signed Q1.6 mantissas."""
    lanes = panel.reshape(-1, 8)
    exponent = np.frexp(np.abs(lanes).max(axis=1))[1] - 1
    result = np.empty((len(lanes), 9), dtype=np.uint8)
    result[:, 0] = (exponent + 127).clip(0, 254)
    scaled = np.ldexp(lanes, 6 - exponent[:, None])
    result[:, 1:] = np.rint(scaled).clip(-128, 127).astype(np.int8).view(np.uint8)
    return result


def _check_roundtrip(weights, encoded):
    k, n = weights.shape
    values = np.ldexp(encoded[:, 1:].view(np.int8).astype(np.float32), encoded[:, :1].astype(np.int32) - 133)
    panels = values.reshape(n // 128, k // 64, 8, 8, 2, 8, 8)
    decoded = panels.transpose(0, 2, 4, 5, 1, 3, 6).reshape(n, k).T

    def dot(x, y):
        return np.einsum('ij,ij->', x, y, dtype=np.float64)

    norm = np.sqrt(dot(weights, weights) * dot(decoded, decoded))
    if not np.isfinite(norm) or norm == 0 or dot(weights, decoded) / norm < 0.9998:
        raise ValueError('BGE-M3 weight packing lost too much precision')


def _bf16(vector, size):
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError('Invalid BGE-M3 parameter vector')
    result = vector.astype(bfloat16)
    if not np.isfinite(result).all():
        raise ValueError('BGE-M3 parameter outside BF16 range')
    return result


def _pack_matrix(weights, bias, inline_bias):
    k, n = weights.shape
    if not k or k % 64 or not n or n % 128 or not np.isfinite(weights).all():
        raise ValueError('Invalid BGE-M3 projection matrix')
    # Panels are ordered by output column group, then by reduction tile.
    panels = weights.T.reshape(n // 128, 8, 2, 8, k // 64, 8, 8).transpose(0, 4, 1, 5, 2, 3, 6)
    encoded = _encode(panels)
    _check_roundtrip(weights, encoded)
    blocks = encoded.reshape(n // 128, k // 64, PANEL_BYTES)
    if not inline_bias:
        return blocks
    extra = np.zeros((n // 128, 1, PANEL_BYTES), dtype=np.uint8)
    extra[:, 0, :256].view(bfloat16)[:] = _bf16(bias, n).reshape(-1, 128)
    return np.concatenate((blocks, extra), axis=1)


def _projection(weight, layer, op, params, vectors):
    def pair(path):
        key = f'encoder.layer.{layer}.{path}'
        return weight(key + '.weight'), weight(key + '.bias')

    if op != 'qkv':
        return pair(PROJECTIONS[op])
    q, k, v = (pair('attention.self.' + name) for name in ('query', 'key', 'value'))
    # The attention kernel exponentiates base two. Scale only the query, including its bias.
    scale = np.float32(np.log2(np.e) / 8)
    matrix, bias = (np.concatenate((a * scale, b, c), axis=-1) for a, b, c in zip(q, k, v, strict=True))
    qkv, attention, output = vectors
    params[qkv : qkv + 3072] = _bf16(bias, 3072)
    for offset, path in [(attention, 'attention.output.LayerNorm'), (output, 'output.LayerNorm')]:
        gamma, beta = pair(path)
        params[offset : offset + 1024] = _bf16(gamma, 1024)
        params[offset + 1024 : offset + 2048] = _bf16(beta, 1024)
    return matrix, bias


def pack(root: Path, stage: Path) -> list[int]:
    """Write blocks.bin and params.bin in a fresh stage and return FP32 embedding byte offsets."""
    if sys.byteorder != 'little':
        raise ValueError('The XRT encoder requires little-endian data')
    fields, products, vectors = _read_plan(stage)
    blocks_path, params_path = stage / 'blocks.bin', stage / 'params.bin'
    for path in (blocks_path, params_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    data = root / 'onnx' / 'model.onnx_data'
    original = data.stat()
    weight, offsets = read_weights(root)
    params = np.zeros(fields['c_size'][0], dtype=bfloat16)
    first = fields['first_norm'][0]
    params[first : first + 1024] = 1
    header = params[:32].view(np.int32)
    header[:9] = fields['plan'][1:]
    header[14:16] = [1024, 1024]
    with ExitStack() as cleanup:
        with blocks_path.open('xb') as blocks:
            cleanup.callback(blocks_path.unlink, missing_ok=True)
            for layer, op, k, n, inline_bias, start in products:
                w, b = _projection(weight, layer, op, params, vectors[layer])
                if blocks.tell() != start * 9 or w.shape != (k, n):
                    raise ValueError(f'Unexpected XRT projection at layer {layer}, {op}')
                _pack_matrix(w, b, inline_bias).tofile(blocks)
            if blocks.tell() != fields['b_size'][0] * 9:
                raise ValueError('Unexpected XRT block count')
        with params_path.open('xb') as output:
            cleanup.callback(params_path.unlink, missing_ok=True)
            params.tofile(output)
        current = data.stat()
        if (original.st_dev, original.st_ino, original.st_ctime_ns) != (
            current.st_dev,
            current.st_ino,
            current.st_ctime_ns,
        ):
            raise ValueError('BGE-M3 weights changed during packing')
        cleanup.pop_all()
    return offsets
