"""Exercise the offline DD export on CPU without AMD libraries or model downloads."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from scripts import prepare_xdna as xdna


def test_external_weight_bounds_and_type():
    tensor = TensorProto(name='bias', data_type=TensorProto.FLOAT, dims=[1024], data_location=1)
    for key, value in (('location', 'model.onnx_data'), ('offset', '16'), ('length', '4096')):
        tensor.external_data.add(key=key, value=value)
    assert xdna.offset(tensor, (1024,), 4112) == 16
    with pytest.raises(ValueError):
        xdna.offset(tensor, (1024,), 4111)
    with pytest.raises(ValueError):
        xdna.offset(tensor, (1, 1024), 4112)
    tensor.data_type = TensorProto.INT32
    with pytest.raises(ValueError):
        xdna.offset(tensor, (1024,), 4112)
    tensor.data_type = TensorProto.FLOAT
    tensor.external_data[0].value = '../other.onnx_data'
    with pytest.raises(ValueError):
        xdna.offset(tensor, (1024,), 4112)


def test_onnx_source_structure_and_nonoverlapping_weights(tmp_path, monkeypatch):
    # Keep real ONNX external-data handling and layer names with tiny test matrices.
    monkeypatch.setitem(xdna.EMBEDDINGS, 'embeddings.word_embeddings.weight', (3, 1024))
    monkeypatch.setitem(xdna.EMBEDDINGS, 'embeddings.position_embeddings.weight', (4, 1024))
    monkeypatch.setattr(xdna, 'PROJECTIONS', dict.fromkeys(xdna.PROJECTIONS, (2, 2)))
    inputs = [
        helper.make_tensor_value_info(name, TensorProto.INT64, ['b', 's'])
        for name in ('input_ids', 'attention_mask')
    ]
    output = helper.make_tensor_value_info('last_hidden_state', TensorProto.FLOAT, ['b', 's', 1024])
    nodes = [helper.make_node('Gather', ['embeddings.word_embeddings.weight', 'input_ids'], [output.name])]
    shapes = dict(xdna.EMBEDDINGS)
    for i in range(24):
        prefix = f'encoder.layer.{i}.'
        for path in xdna.PROJECTIONS:
            matrix = f'matrix.{i}.{path}'
            shapes[matrix] = (2, 2)
            shapes[prefix + path + '.bias'] = (2,)
            op = f'/encoder/layer.{i}/{path.replace(".", "/")}/MatMul'
            nodes.append(helper.make_node('MatMul', [matrix, matrix], [op + '_output'], name=op))
        for path in ('attention.output', 'output'):
            for field in ('weight', 'bias'):
                shapes[f'{prefix}{path}.LayerNorm.{field}'] = (1024,)
            op = prefix + path
            nodes.append(helper.make_node('MatMul', [matrix, matrix], [op + '_output'], name=op))
    tensors = [numpy_helper.from_array(np.ones(shape, np.float32), key) for key, shape in shapes.items()]
    model = helper.make_model(helper.make_graph(nodes, 'test', inputs, [output], tensors))
    source = tmp_path / 'onnx' / 'model.onnx'
    source.parent.mkdir()
    onnx.save_model(model, source, save_as_external_data=True, location='model.onnx_data', size_threshold=0)

    weight, offsets = xdna.read_weights(tmp_path)
    assert offsets == [0, 3 * 4096, 7 * 4096, 8 * 4096, 9 * 4096]
    last = weight('encoder.layer.23.output.dense.weight')
    assert isinstance(last, np.memmap) and np.all(last == 1)
    model = onnx.load(source, load_external_data=False)
    model.graph.output[0].type.tensor_type.elem_type = TensorProto.INT64
    source.write_bytes(model.SerializeToString())
    with pytest.raises(ValueError, match='encoder output'):
        xdna.read_weights(tmp_path)
    model.graph.output[0].type.tensor_type.elem_type = TensorProto.FLOAT
    for item in model.graph.initializer[1].external_data:
        if item.key == 'offset':
            item.value = '4'
    source.write_bytes(model.SerializeToString())
    with pytest.raises(ValueError, match='overlap'):
        xdna.read_weights(tmp_path)


@pytest.mark.parametrize('masked', [True, False])
def test_real_encoder_topology_and_packing(masked):
    seen = []

    def weight(name):
        seen.append(name)
        if name.endswith('.weight') and 'LayerNorm' not in name:
            shape = (1024, 4096) if 'intermediate.' in name else (1024, 1024)
            if name.endswith('.output.dense.weight') and 'attention' not in name:
                shape = (4096, 1024)
        else:
            shape = (4096,) if 'intermediate.' in name else (1024,)
        return np.broadcast_to(np.float32(0), shape)

    def shuffle(op, w, b, conf):
        assert op == 'SDGemm' and conf['backend'] == 'aie2p'
        assert conf['bias_enable'] and not conf['preemption']
        assert tuple(conf['input_shape']) == (1, 1024, w.shape[0])
        assert w.shape[1] == b.size
        return np.arange(4, dtype='u1')

    graph = xdna.build_layers(weight, shuffle, masked)
    assert [t.name for t in graph.input] == (['x', 'valid'] if masked else ['x'])
    if masked:
        assert graph.input[1].type.tensor_type.elem_type == TensorProto.INT32
        assert graph.input[1].type.tensor_type.shape.dim[0].dim_value == 4
    for t in (graph.input[0], graph.output[0]):
        assert t.type.tensor_type.elem_type == TensorProto.BFLOAT16
        assert [d.dim_value for d in t.type.tensor_type.shape.dim] == [1, 1024, 1024]
    assert len(set(seen)) == 24 * 16
    assert len(graph.node) == 24 * 11
    assert len(graph.initializer) == 24 * 10
    assert graph.node[-1].output[0] == 'y'
    for i in range(24):
        ops = graph.node[i * 11 : (i + 1) * 11]
        assert ops[0].input[0] == ('x' if i == 0 else f'L{i - 1}_y')
        assert [op.op_type for op in ops] == [
            'SDGemm',
            'SDGemm',
            'SDGemm',
            'SDMHA',
            'SDGemm',
            'SDAdd',
            'SDLayerNorm',
            'SDGemm',
            'SDGemm',
            'SDAdd',
            'SDLayerNorm',
        ]
        assert ('valid' in ops[3].input) == masked
        attrs = {a.name: helper.get_attribute_value(a) for a in ops[3].attribute}
        assert attrs['is_flash_mha'] == 1 and attrs['num_heads'] == 16
        assert attrs.get('valid_seq_mask', 0) == int(masked)
        assert any(a.name == 'nonlinear' and a.s == b'Gelu' for a in ops[7].attribute)


@pytest.mark.parametrize('masked', [True, False])
def test_metadata_paths_and_dtype(tmp_path, masked):
    stage = tmp_path / 'stage'
    stage.mkdir()
    final = tmp_path / 'final'
    const = stage / '0.const'
    const.write_bytes(b'1234')
    graph = helper.make_graph([], 'DD', [], [], [TensorProto(name='w_L0_query')])
    tensors = {'w_L0_query': {'file_name': str(const), 'file_size': 4, 'size_in_bytes': 4}}
    ops = [{'type': 'SDMHA', 'in_args': ['q', 'k', 'v'], 'attrs': {'is_flash_mha': 1}}]
    packed = {'in': {'buffer_size': 2097152, 'packed_tensors': ['x']}}
    if masked:
        ops[0]['in_args'].append('valid')
        ops[0]['attrs']['valid_seq_mask'] = 1
        packed['in'] = {'buffer_size': 2097168, 'packed_tensors': ['x', 'valid']}
        tensors['valid'] = {'offset': 2097152, 'size_in_bytes': 16}
    fuse = SimpleNamespace(
        prepare_metadata=lambda _graph, directory: (None, ops, packed, tensors),
        save_tensors_to_json=lambda file, *data: Path(file).write_text(json.dumps(data[1:])),
    )
    dd = SimpleNamespace(onnx_graph=SimpleNamespace(ONNXGraph=lambda g: g), fuse=fuse)
    xdna.save_metadata(dd, graph, stage, final)
    original = json.loads((stage / 'meta.json').read_text())
    actual = original[2]['w_L0_query']
    assert actual['dtype'] == 'bfp16ebs8'
    assert actual['file_name'] == str(final / '0.const')
    assert ('valid' in original[2]) == masked
    assert ('valid' in original[0][0]['in_args']) == masked
    assert (stage / 'full.json').is_file() == masked
    full = json.loads((stage / 'full.json').read_text()) if masked else original
    assert full[0] == [{'type': 'SDMHA', 'in_args': ['q', 'k', 'v'], 'attrs': {'is_flash_mha': 1}}]
    assert full[1]['in'] == {'buffer_size': 2097152, 'packed_tensors': ['x']}
    assert full[2] == {'w_L0_query': actual}
    with pytest.raises(ValueError):
        xdna.save_metadata(dd, graph, stage, final)


def test_worker_binds_artifacts_to_original_weights(tmp_path, monkeypatch):
    root = tmp_path / 'model'
    (root / 'onnx').mkdir(parents=True)
    weights = root / 'onnx' / 'model.onnx_data'
    weights.write_bytes(b'original')
    stage = tmp_path / 'stage'
    stage.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        sys.modules, 'ryzenai_dynamic_dispatch', SimpleNamespace(sd=SimpleNamespace(gemm_wts_shuffle=None))
    )
    monkeypatch.setattr(xdna, 'save_tokenizer', lambda *_: None)
    monkeypatch.setattr(xdna, 'read_weights', lambda _root: (None, [0, 4, 8, 12, 16]))
    monkeypatch.setattr(xdna, 'build_layers', lambda *_, masked: None)
    monkeypatch.setattr(xdna, 'save_metadata', lambda *_: None)
    xdna.export_worker(root, stage, tmp_path / 'output')
    assert (stage / 'offsets.txt').read_text().split() == ['0', '4', '8', '12', '16']
    assert (stage / 'weights.sha256').read_text() == hashlib.sha256(b'original').hexdigest() + '\n'
    monkeypatch.setattr(xdna, 'save_metadata', lambda *_: weights.write_bytes(b'changed'))
    with pytest.raises(ValueError, match='changed'):
        xdna.export_worker(root, stage, tmp_path / 'output')


def test_prepare_refuses_overwrite_and_cleans_failed_export(tmp_path, monkeypatch):
    root = tmp_path / 'model'
    root.mkdir()
    output = tmp_path / 'export'
    monkeypatch.setattr(xdna, 'available_gib', lambda: 3.9)
    with pytest.raises(MemoryError):
        xdna.prepare(root, output)
    assert not output.exists()
    with pytest.raises(ValueError):
        xdna.prepare(root, root / 'profile')
    monkeypatch.setattr(xdna, 'available_gib', lambda: 8)
    with pytest.raises(RuntimeError, match='export failed'):
        xdna.prepare(root, output)
    assert set(tmp_path.iterdir()) == {root}
    output.mkdir()
    (output / 'meta.json').write_text('working')
    with pytest.raises(FileExistsError):
        xdna.prepare(root, output)
    assert (output / 'meta.json').read_text() == 'working'
    assert set(tmp_path.iterdir()) == {root, output}
