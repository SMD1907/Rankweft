"""Derive the two optional 576-row DD plans from the standard BGE-M3 export."""

import json
from math import prod

ROWS = 576
BLOCK = (
    ['SDGemm'] * 3 + ['SDMHA', 'SDGemm', 'SDAdd', 'SDLayerNorm'] + ['SDGemm'] * 2 + ['SDAdd', 'SDLayerNorm']
)


def _short_tensor(tensor):
    shape = tensor['shape']
    if (
        shape not in ([1, 1024, 1024], [1, 1024, 4096], [1, 16, 1024, 64])
        or tensor['dtype'] != 'bfloat16'
        or not tensor['size_in_bytes'] == tensor['op_tensor_size'] == prod(shape) * 2
    ):
        raise ValueError('Unexpected BGE-M3 activation tensor')
    shape[-2] = ROWS
    tensor['size_in_bytes'] = tensor['op_tensor_size'] = prod(shape) * 2


def _short_op(op):
    if op['type'] == 'SDMHA':
        shape = op['attrs']['input_shape']['value']
        if shape != ['1', '1024', '64', '1024']:
            raise ValueError('Unexpected BGE-M3 attention dimensions')
        shape[1] = shape[3] = str(ROWS)
        return
    fields = ('a_shape', 'b_shape', 'c_shape') if op['type'] == 'SDAdd' else ('input_shape', 'output_shape')
    for field in fields:
        shape = op['attrs'][field]['value']
        if len(shape) != 3 or shape[:2] != ['1', '1024']:
            raise ValueError('Unexpected BGE-M3 operator dimensions')
        shape[1] = str(ROWS)


def _shorten(plan, *, masked):
    ops, tensors = plan['op_list'], plan['tensor_map']
    if len(ops) != 24 * len(BLOCK) or ('valid' in tensors) != masked:
        raise ValueError('Expected 24 BGE-M3 layers with matching mask mode')
    if not masked:
        _short_tensor(tensors['x'])
    for layer in range(24):
        block = ops[layer * len(BLOCK) : (layer + 1) * len(BLOCK)]
        if (
            [op['type'] for op in block] != BLOCK
            or ('valid' in block[3]['in_args']) != masked
            or ('valid_seq_mask' in block[3]['attrs']) != masked
        ):
            raise ValueError(f'Unexpected DD block at layer {layer}')
        # Masked SDMHA needs 1024 rows. Keep the first block intact and shorten
        # only the token-wise operators after attention in later blocks.
        for pos, op in enumerate(block):
            if not masked or (layer > 0 and pos >= 4):
                _short_op(op)
            # The first block output and later context tensors use shorter
            # logical views. The runtime verifies all physical reads and writes.
            if not masked or pos == len(block) - 1 or (layer > 0 and pos >= 3):
                _short_tensor(tensors[op['out_args'][0]])
    for group in ('in', 'out', 'scratch'):
        buffer = plan['fused_tensors'][group]
        offset = 0
        for name in buffer['packed_tensors']:
            tensor = tensors[name]
            tensor['offset'] = offset
            offset += tensor['size_in_bytes']
        buffer['buffer_size'] = offset


def save_short_plans(stage):
    """Write additional metadata in the export stage, reusing every packed constant."""
    for source, target in (('meta.json', 'mixed.json'), ('full.json', 'plain576.json')):
        plan = json.loads((stage / source).read_bytes())
        _shorten(plan, masked=source == 'meta.json')
        (stage / target).write_text(json.dumps(plan), encoding='utf-8')
