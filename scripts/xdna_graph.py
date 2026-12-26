"""Describe the two BGE-M3 plans and their common packed weights for AMD Dynamic Dispatch."""

from pathlib import Path

import ml_dtypes
import numpy as np
from onnx import TensorProto, helper, numpy_helper

HIDDEN = (1, 1024, 1024)


class _Encoder:
    """Append AMD operators and their packed constants to a single encoder graph."""

    def __init__(self, graph, weight, shuffle):
        self.graph = graph
        self.weight = weight
        self.shuffle = shuffle

    def op(self, kind, args, out, shape=HIDDEN, **attrs):
        attrs.setdefault('in_dtypes', ['bfloat16', 'bfloat16'])
        attrs.update(ctrl_packet=1, out_dtypes=['bfloat16'])
        node = helper.make_node(kind, args, [out], name='op_' + out, domain='com.ryzenai', **attrs)
        self.graph.node.append(node)
        if out != 'y':
            self.graph.value_info.append(helper.make_tensor_value_info(out, TensorProto.BFLOAT16, shape))
        return out

    def gemm(self, x, path, out, trans=False, gelu=False):
        w, b = self.weight(path + '.weight'), self.weight(path + '.bias')
        before, after = (1, 1024, w.shape[0]), (1, 1024, w.shape[1])
        config = dict(
            backend='aie2p',
            ctrl_packet=True,
            preemption=False,
            bias_enable=True,
            input_shape=np.asarray(before, dtype=np.int32),
            trans_head=int(trans),
            head_num=16 if trans else 1,
            nonlinear='Gelu' if gelu else '',
        )
        packed = self.shuffle('SDGemm', w, b, config)
        name = 'w_' + out
        self.graph.initializer.append(numpy_helper.from_array(packed.reshape(-1), name))
        attrs = {'trans_head': 1, 'head_num': 16} if trans else {}
        if gelu:
            attrs['nonlinear'] = 'Gelu'
        return self.op(
            'SDGemm',
            [x, name],
            out,
            (1, 16, 1024, 64) if trans else after,
            input_shape=before,
            output_shape=after,
            weight_shape=w.shape,
            bias_enable=1,
            in_dtypes=['bfloat16', 'bfp16ebs8', 'bfloat16'],
            **attrs,
        )

    def norm(self, x, path, out):
        args = [x]
        for field in ('weight', 'bias'):
            value = self.weight(f'{path}.LayerNorm.{field}').astype(ml_dtypes.bfloat16)
            args.append(f'{field}_{out}')
            self.graph.initializer.append(numpy_helper.from_array(value, args[-1]))
        return self.op(
            'SDLayerNorm',
            args,
            out,
            input_shape=HIDDEN,
            output_shape=HIDDEN,
            gamma_shape=(1024,),
            beta_shape=(1024,),
            axis=-1,
            epsilon=1e-5,
        )

    def add(self, x, y, out):
        return self.op('SDAdd', [x, y], out, a_shape=HIDDEN, b_shape=HIDDEN, c_shape=HIDDEN, is_bias_add=0)


def build_layers(weight, shuffle, masked):
    """Assemble 24 attention/FFN blocks. The host supplies embeddings and pools the last CLS."""
    tensor = helper.make_tensor_value_info
    inputs = [tensor('x', TensorProto.BFLOAT16, HIDDEN)]
    if masked:
        # SDMHA takes the inclusive last key index, followed by three zeros.
        inputs.append(tensor('valid', TensorProto.INT32, [4]))
    graph = helper.make_graph([], 'DD', inputs, [tensor('y', TensorProto.BFLOAT16, HIDDEN)])
    encoder = _Encoder(graph, weight, shuffle)
    x = 'x'
    for i in range(24):
        path, prefix = f'encoder.layer.{i}.', f'L{i}_'
        qkv = [
            encoder.gemm(x, path + 'attention.self.' + role, prefix + role, trans=True)
            for role in ('query', 'key', 'value')
        ]
        context = encoder.op(
            'SDMHA',
            qkv + (['valid'] if masked else []),
            prefix + 'context',
            input_shape=[1, 1024, 64, 1024],
            num_heads=16,
            is_flash_mha=1,
            op_version='v2',
            **({'valid_seq_mask': 1} if masked else {}),
        )
        dense = encoder.gemm(context, path + 'attention.output.dense', prefix + 'proj')
        residual = encoder.add(x, dense, prefix + 'ares')
        hidden = encoder.norm(residual, path + 'attention.output', prefix + 'anorm')
        up = encoder.gemm(hidden, path + 'intermediate.dense', prefix + 'up', gelu=True)
        down = encoder.gemm(up, path + 'output.dense', prefix + 'down')
        residual = encoder.add(hidden, down, prefix + 'res')
        x = encoder.norm(residual, path + 'output', 'y' if i == 23 else prefix + 'y')
    return graph


def remove_mask(ops, buffers, tensors):
    """Derive the full-length graph in place, keeping the shared packed constants."""
    valid = tensors.pop('valid')
    inputs = buffers['in']
    if (
        inputs['packed_tensors'] != ['x', 'valid']
        or valid['size_in_bytes'] != 16
        or inputs['buffer_size'] != valid['offset'] + 16
    ):
        raise ValueError('Unexpected Dynamic Dispatch input layout')
    inputs['packed_tensors'] = ['x']
    inputs['buffer_size'] = valid['offset']
    for op in ops:
        if op['type'] == 'SDMHA':
            if op['in_args'].pop() != 'valid':
                raise ValueError('Missing SDMHA mask input')
            del op['attrs']['valid_seq_mask']


def save_metadata(dd, graph, stage, output):
    meta = dd.fuse.prepare_metadata(dd.onnx_graph.ONNXGraph(graph), str(stage))
    for tensor in graph.initializer:
        entry = meta[3][tensor.name]
        path = Path(entry['file_name'])
        if path.parent != stage or path.is_symlink() or not path.is_file():
            raise ValueError(f'Unexpected DD constant path: {path}')
        if not path.stat().st_size == entry['file_size'] == entry['size_in_bytes']:
            raise ValueError(f'Invalid DD constant size: {path}')
        # The SDK records absolute paths; only the final directory survives publication.
        entry['file_name'] = str(output / path.name)
        if tensor.name.startswith('w_'):
            entry['dtype'] = 'bfp16ebs8'
    dd.fuse.save_tensors_to_json(stage / 'meta.json', *meta)
    if 'valid' in meta[3]:
        remove_mask(*meta[1:4])
        dd.fuse.save_tensors_to_json(stage / 'full.json', *meta)
