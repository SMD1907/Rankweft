"""Export the BGE-M3 encoder for AMD Dynamic Dispatch on XDNA2, without opening the NPU."""

import argparse
import hashlib
import math
import multiprocessing
import os
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto

from hub_runtime.bulk import ROOT, model_dir
from hub_runtime.xdna_tokenizer import save_tokenizer
from scripts.onnx_profiles import load_dynamic
from scripts.xdna_graph import build_layers, save_metadata

EMBEDDINGS = {
    'embeddings.word_embeddings.weight': (250002, 1024),
    'embeddings.position_embeddings.weight': (8194, 1024),
    'embeddings.token_type_embeddings.weight': (1, 1024),
    'embeddings.LayerNorm.weight': (1024,),
    'embeddings.LayerNorm.bias': (1024,),
}
PROJECTIONS = {
    'attention.self.query': (1024, 1024),
    'attention.self.key': (1024, 1024),
    'attention.self.value': (1024, 1024),
    'attention.output.dense': (1024, 1024),
    'intermediate.dense': (1024, 4096),
    'output.dense': (4096, 1024),
}


def offset(tensor, shape, file_size):
    """Validate one external FP32 byte range before mapping it or passing it to the host."""
    data = {field.key: field.value for field in tensor.external_data}
    start, size = int(data.get('offset', -1)), int(data.get('length', -1))
    if (
        tensor.data_type != TensorProto.FLOAT
        or tuple(tensor.dims) != shape
        or tensor.data_location != TensorProto.EXTERNAL
        or data.get('location') != 'model.onnx_data'
        or start < 0
        or start % 4
        or size != 4 * math.prod(shape)
        or start + size > file_size
    ):
        raise ValueError(f'Invalid external BGE-M3 tensor: {tensor.name}')
    return start


def read_weights(root):
    source = root / 'onnx' / 'model.onnx'
    data = source.with_name('model.onnx_data')
    model = load_dynamic(root, length=1024)
    graph = model.graph
    if data.is_symlink() or source.is_symlink() or len(graph.output) != 1:
        raise ValueError('Expected the original BGE-M3 ONNX and external weights')
    onnx.checker.check_model(str(source))
    result = graph.output[0]
    output = result.type.tensor_type
    if (
        result.name != 'last_hidden_state'
        or output.elem_type != TensorProto.FLOAT
        or len(output.shape.dim) != 3
        or output.shape.dim[-1].dim_value != 1024
    ):
        raise ValueError('Expected the BGE-M3 encoder output')
    params = {tensor.name: tensor for tensor in graph.initializer}
    matrices = {n.name: n.input[1] for n in graph.node if n.op_type == 'MatMul'}
    sizes = dict(EMBEDDINGS)
    try:
        for i in range(24):
            prefix = f'encoder.layer.{i}.'
            for path, shape in PROJECTIONS.items():
                op = f'/encoder/layer.{i}/{path.replace(".", "/")}/MatMul'
                key = prefix + path
                params[key + '.weight'] = params[matrices[op]]
                sizes[key + '.weight'] = shape
                sizes[key + '.bias'] = (shape[1],)
            for path in ('attention.output', 'output'):
                for field in ('weight', 'bias'):
                    sizes[f'{prefix}{path}.LayerNorm.{field}'] = (1024,)
        length = data.stat().st_size
        offsets = {key: offset(params[key], shape, length) for key, shape in sizes.items()}
    except KeyError as exc:
        raise ValueError(f'Missing BGE-M3 tensor or projection {exc}') from exc
    if len(matrices) != 24 * 8 or len(graph.initializer) != len(sizes):
        raise ValueError('Expected 24 independent BGE-M3 encoder layers')
    ranges = sorted((start, start + 4 * math.prod(sizes[key])) for key, start in offsets.items())
    if any(stop > start for (_, stop), (start, _) in pairwise(ranges)):
        raise ValueError('BGE-M3 external tensor ranges overlap')

    def weight(name):
        return np.memmap(data, dtype='<f4', mode='c', offset=offsets[name], shape=sizes[name])

    return weight, [offsets[key] for key in EMBEDDINGS]


def export_worker(root, stage, output):
    os.chdir(stage)
    data = root / 'onnx' / 'model.onnx_data'
    original = data.stat()
    weight, offsets = read_weights(root)
    save_tokenizer(root, stage)
    import ryzenai_dynamic_dispatch as dd

    graph = build_layers(weight, dd.sd.gemm_wts_shuffle, masked=True)
    save_metadata(dd, graph, stage, output)
    with data.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    current = data.stat()
    if not os.path.samestat(original, current) or current.st_ctime_ns != original.st_ctime_ns:
        raise ValueError('BGE-M3 weights changed during export')
    (stage / 'weights.sha256').write_text(digest + '\n', encoding='ascii')
    (stage / 'offsets.txt').write_text(' '.join(map(str, offsets)) + '\n', encoding='ascii')


def available_gib():
    line = next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    return int(line.split()[1]) / 2**20


def prepare(root, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    root, output = root.resolve(), output.resolve()
    if root in output.parents:
        raise ValueError('Keep the export outside the original model directory')
    if available_gib() < 4:
        raise MemoryError('Less than 4 GiB available')
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix='.xdna-', dir=output.parent) as tmp:
        stage = Path(tmp)
        worker = multiprocessing.get_context('spawn').Process(
            target=export_worker, args=(root, stage, output)
        )
        worker.start()
        try:
            while worker.is_alive():
                if available_gib() < 4:
                    raise MemoryError('Export stopped with less than 4 GiB available')
                worker.join(0.1)
        finally:
            if worker.is_alive():
                worker.kill()
            worker.join()
        if worker.exitcode:
            raise RuntimeError(f'Dynamic Dispatch export failed with exit code {worker.exitcode}')
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=model_dir())
    parser.add_argument('--output', type=Path, default=ROOT / 'build/xdna-bge-m3')
    args = parser.parse_args()
    print(prepare(args.model_dir, args.output))


if __name__ == '__main__':
    main()
