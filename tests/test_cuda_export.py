import numpy as np
import pytest


def test_dynamic_cls_export_preserves_shapes_weights_and_first_token(tmp_path):
    onnx = pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    from onnx import TensorProto, helper, numpy_helper

    from scripts.prepare_long_profiles import prepare

    folder = tmp_path / 'onnx'
    folder.mkdir()
    original = folder / 'model.onnx'
    inputs = [
        helper.make_tensor_value_info(name, TensorProto.INT64, ['batch', 'seq'])
        for name in ('input_ids', 'attention_mask')
    ]
    output = helper.make_tensor_value_info('last_hidden_state', TensorProto.FLOAT, ['batch', 'seq', 1024])
    weights = numpy_helper.from_array(
        np.arange(4 * 1024, dtype=np.float32).reshape(4, 1024), name='token_embeddings'
    )
    gather = helper.make_node('Gather', ['token_embeddings', 'input_ids'], [output.name], axis=0)
    model = helper.make_model(
        helper.make_graph([gather], 'toy-encoder', inputs, [output], [weights]),
        opset_imports=[helper.make_opsetid('', 17)],
        ir_version=8,
    )
    onnx.save_model(
        model, str(original), save_as_external_data=True, location='model.onnx_data', size_threshold=0
    )
    prepare(tmp_path)
    prepare(tmp_path)
    derived = folder / 'bge-m3-cls-dynamic.onnx'
    graph = onnx.load(derived, load_external_data=False)
    assert all(
        [dim.dim_param for dim in inp.type.tensor_type.shape.dim] == ['batch', 'seq']
        for inp in graph.graph.input
    )
    assert any(
        field.key == 'location' and field.value == 'model.onnx_data'
        for field in graph.graph.initializer[0].external_data
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    providers = ['CPUExecutionProvider']
    before = ort.InferenceSession(str(original), sess_options=options, providers=providers)
    after = ort.InferenceSession(str(derived), sess_options=options, providers=providers)
    ids = np.array([[1, 0, 3], [2, 1, 0]], dtype=np.int64)
    feeds = {'input_ids': ids, 'attention_mask': np.ones_like(ids)}
    np.testing.assert_array_equal(after.run(None, feeds)[0], before.run(None, feeds)[0][:, 0, :])


def test_fp16_export_keeps_fp32_io_and_stores_separate_half_precision_weights(tmp_path, monkeypatch):
    onnx = pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    from onnx import TensorProto, helper, numpy_helper

    from scripts import prepare_cuda_fp16 as exporter

    source = tmp_path / 'fp32.onnx'
    folder = tmp_path / 'fp16'
    folder.mkdir()
    target = folder / 'model.onnx'
    inputs = [helper.make_tensor_value_info('input', TensorProto.FLOAT, ['batch', 4])]
    outputs = [helper.make_tensor_value_info('embedding', TensorProto.FLOAT, ['batch', 1024])]
    data = np.linspace(-1, 1, 4096, dtype=np.float32).reshape(4, 1024)
    weights = numpy_helper.from_array(data, name='weights')
    matmul = helper.make_node('MatMul', ['input', 'weights'], ['embedding'])
    graph = helper.make_graph([matmul], 'dense', inputs, outputs, [weights])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=8)
    onnx.save_model(
        model, str(source), save_as_external_data=True, location='fp32.onnx_data', size_threshold=0
    )
    convert = exporter.convert_float_to_float16

    def convert_loaded_graph(graph, **options):
        assert isinstance(graph, onnx.ModelProto)
        assert graph.graph.initializer[0].raw_data
        assert options['disable_shape_infer']
        return convert(graph, **options)

    monkeypatch.setattr(exporter, 'convert_float_to_float16', convert_loaded_graph)
    exporter.export_fp16(source, target)
    assert sorted(path.name for path in tmp_path.glob('*.onnx')) == ['fp32.onnx']
    half = onnx.load(target, load_external_data=False)
    assert half.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert half.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert half.graph.initializer[0].data_type == TensorProto.FLOAT16
    assert (folder / 'model.onnx_data').stat().st_size == data.nbytes // 2
    assert (tmp_path / 'fp32.onnx_data').stat().st_size == data.nbytes
    runtime = ort.InferenceSession(str(target), providers=['CPUExecutionProvider'])
    values = np.array([[1.0, -0.5, 0.25, 0.5]], dtype=np.float32)
    (result,) = runtime.run(None, {'input': values})
    np.testing.assert_allclose(result, values @ data, atol=0.001)


def test_selecting_fp16_requires_its_own_graph_and_weights(tmp_path):
    from hub_runtime.embedding_manager import EmbeddingHub, cuda_graph

    fp32 = cuda_graph(tmp_path, 'fp32')
    fp16 = cuda_graph(tmp_path, 'fp16')
    fp32.parent.mkdir()
    fp32.touch()
    (fp32.parent / 'model.onnx_data').touch()
    hub = EmbeddingHub(tmp_path, backend='cuda', engine_settings={'cuda_precision': 'fp16'})
    try:
        assert not hub.catalog()['bge-m3:cls1024'].available
        fp16.parent.mkdir()
        fp16.touch()
        assert not hub.catalog()['bge-m3:cls1024'].available
        (fp16.parent / 'model.onnx_data').touch()
        assert hub.catalog()['bge-m3:cls1024'].available
        assert hub.catalog()['bge-m3:cls1024'].graph == str(fp16)
    finally:
        hub.close()
