"""Verify optional DD plans using CPU-only fixtures."""

import json
import sys
from math import prod
from types import SimpleNamespace

import numpy as np
import pytest
from onnx import helper

from scripts import prepare_xdna
from scripts.xdna_graph import remove_mask
from scripts.xdna_short import save_short_plans


@pytest.mark.parametrize('enabled', [False, True])
def test_short_plans_are_opt_in(tmp_path, monkeypatch, enabled):
    observed = []
    model, output = tmp_path / 'model', tmp_path / 'new'
    args = ['build-xdna', '--model-dir', str(model), '--output', str(output)]
    if enabled:
        args.append('--short-plans')

    def prepare(root, target, *, short_plans=False, resident_program=None):
        assert resident_program is None
        observed.append((root, target, short_plans))
        return target

    monkeypatch.setattr(sys, 'argv', args)
    monkeypatch.setattr(prepare_xdna, 'prepare', prepare)
    prepare_xdna.main()
    assert observed == [(model, output, enabled)]


def _weight(name):
    role, field = name.split('.', 3)[-1].rsplit('.', 1)
    shape = prepare_xdna.PROJECTIONS.get(role, (1024,))
    return np.broadcast_to(np.float32(0), shape if field == 'weight' else (shape[-1],))


def _metadata(_dd, graph, stage, output):
    """Translate the real ONNX graph's dimensions to the SDK's serialized shape format."""
    ops = []
    for node in graph.node:
        attrs = {
            a.name: {'value': list(map(str, helper.get_attribute_value(a)))}
            for a in node.attribute
            if a.name.endswith('_shape')
        }
        if node.op_type == 'SDMHA':
            attrs['valid_seq_mask'] = {'value': ['1']}
        ops.append(dict(type=node.op_type, attrs=attrs, in_args=list(node.input), out_args=list(node.output)))
    buffers, tensors = {}, {}
    for group, values in [('in', graph.input), ('out', graph.output), ('scratch', graph.value_info)]:
        offset = 0
        for value in values:
            shape = [d.dim_value for d in value.type.tensor_type.shape.dim]
            mask = value.name == 'valid'
            size = prod(shape) * (4 if mask else 2)
            tensors[value.name] = dict(
                shape=shape,
                dtype='int32' if mask else 'bfloat16',
                offset=offset,
                size_in_bytes=size,
                op_tensor_size=size,
            )
            offset += size
        buffers[group] = dict(buffer_size=offset, packed_tensors=[v.name for v in values])
    tensors['weight'] = dict(file_name=str(output / '0.const'), shape=[4], offset=0)
    buffers['const'] = dict(packed_tensors=['weight'], buffer_size=4)
    plan = dict(op_list=ops, tensor_map=tensors, fused_tensors=buffers)
    (stage / 'meta.json').write_text(json.dumps(plan))
    remove_mask(ops, buffers, tensors)
    (stage / 'full.json').write_text(json.dumps(plan))


def _shuffle(*_):
    return np.zeros(4, dtype='u1')


@pytest.mark.parametrize('enabled', [False, True])
def test_short_export_keeps_original_plans_and_shared_weights(tmp_path, monkeypatch, enabled):
    stage = tmp_path / 'stage'
    stage.mkdir()
    (tmp_path / 'onnx').mkdir()
    (tmp_path / 'onnx' / 'model.onnx_data').write_bytes(b'original')
    monkeypatch.chdir(tmp_path)
    dd = SimpleNamespace(sd=SimpleNamespace(gemm_wts_shuffle=_shuffle))
    monkeypatch.setitem(sys.modules, 'ryzenai_dynamic_dispatch', dd)
    monkeypatch.setattr(prepare_xdna, 'read_weights', lambda _root: (_weight, []))
    monkeypatch.setattr(prepare_xdna, 'save_tokenizer', lambda *_: None)
    monkeypatch.setattr(prepare_xdna, 'save_metadata', _metadata)
    prepare_xdna.export_worker(tmp_path, stage, tmp_path / 'new', short_plans=enabled)
    expected = {'meta.json', 'full.json'}
    if enabled:
        expected.update({'mixed.json', 'plain576.json'})
    assert {file.name for file in stage.glob('*.json')} == expected
    for source, target in [('meta.json', 'mixed.json'), ('full.json', 'plain576.json')]:
        original = json.loads((stage / source).read_bytes())
        assert original['tensor_map']['y']['shape'] == [1, 1024, 1024]
        if not enabled:
            continue
        plan = json.loads((stage / target).read_bytes())
        tensors, buffers, ops = plan['tensor_map'], plan['fused_tensors'], plan['op_list']
        masked = target == 'mixed.json'
        rows = 1024 if masked else 576
        assert len(ops) == 264
        assert buffers['const'] == original['fused_tensors']['const']
        assert tensors['weight'] == original['tensor_map']['weight']
        assert buffers['in']['packed_tensors'] == (['x', 'valid'] if masked else ['x'])
        assert tensors['x']['shape'] == [1, rows, 1024]
        assert tensors['y']['shape'] == [1, 576, 1024]
        assert buffers['out']['buffer_size'] == 576 * 2048
        assert buffers['scratch']['buffer_size'] == (470417408 if masked else 395182080)
        if masked:
            assert tensors['valid']['offset'] == 1024 * 2048
        for i in range(24):
            block = ops[i * 11 : (i + 1) * 11]
            mha = block[3]
            assert ('valid' in mha['in_args']) == masked
            assert ('valid_seq_mask' in mha['attrs']) == masked
            assert mha['attrs']['input_shape']['value'] == ['1', str(rows), '64', str(rows)]
            assert tensors[f'L{i}_query']['shape'] == [1, 16, rows, 64]
            tail = 1024 if masked and i == 0 else 576
            assert tensors[f'L{i}_context']['shape'] == [1, tail, 1024]
            assert tensors[f'L{i}_up']['shape'] == [1, tail, 4096]
            assert block[7]['attrs']['weight_shape']['value'] == ['1024', '4096']
            assert block[10]['attrs']['input_shape']['value'] == ['1', str(tail), '1024']
        assert tensors['L0_y']['shape'] == [1, 576, 1024]


@pytest.mark.parametrize('error', ['layer', 'mask', 'mask_attribute', 'shape'])
def test_short_plans_reject_incompatible_metadata(tmp_path, error):
    graph = prepare_xdna.build_layers(_weight, _shuffle, masked=True)
    _metadata(None, graph, tmp_path, tmp_path)
    source = tmp_path / 'meta.json'
    plan = json.loads(source.read_bytes())
    if error == 'layer':
        plan['op_list'].pop()
    elif error == 'mask':
        plan['op_list'][3]['in_args'].pop()
    elif error == 'mask_attribute':
        del plan['op_list'][3]['attrs']['valid_seq_mask']
    else:
        plan['tensor_map']['L1_context']['size_in_bytes'] = 1
    source.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        save_short_plans(tmp_path)
    assert not (tmp_path / 'mixed.json').exists()
