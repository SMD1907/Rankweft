"""Read and publish BGE graphs beside their immutable external tensors."""

import os
import tempfile
from pathlib import Path

import onnx
from onnx import TensorProto


def load_dynamic(root, *, length, batch=1):
    source = root / 'onnx' / 'model.onnx'
    graph = onnx.load(source, load_external_data=False)
    weights = source.with_name('model.onnx_data')
    locations = {
        entry.value
        for tensor in graph.graph.initializer
        for entry in tensor.external_data
        if entry.key == 'location'
    }
    if locations != {weights.name} or not weights.is_file():
        raise ValueError(f'Expected the dynamic ONNX with {weights}')
    inputs = graph.graph.input
    if {value.name for value in inputs} != {'input_ids', 'attention_mask'}:
        raise ValueError('Unexpected BGE graph inputs')
    for value in inputs:
        tensor = value.type.tensor_type
        dims = tensor.shape.dim
        if tensor.elem_type != TensorProto.INT64 or len(dims) != 2 or not all(d.dim_param for d in dims):
            raise ValueError('Expected int64 inputs with dynamic batch and sequence dimensions')
        if length is not None:
            dims[0].dim_value = batch
            dims[1].dim_value = length
    return graph


def publish(graph, target):
    """Use a hard link for atomic create-only publication after validation."""
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix='.onnx', delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        onnx.save(graph, str(temporary))
        onnx.checker.check_model(str(temporary))
        try:
            os.link(temporary, target)
        except FileExistsError:
            if target.read_bytes() != temporary.read_bytes():
                raise FileExistsError(f'Different profile already exists: {target}') from None
    finally:
        temporary.unlink(missing_ok=True)
    return target
