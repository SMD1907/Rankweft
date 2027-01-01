"""Small real ORT graphs for both static exports, without external downloads."""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from scripts import prepare_long_profiles, prepare_reranker


def make_graph(root, *, rank=False):
    folder = root / 'onnx'
    folder.mkdir()
    inputs = [
        helper.make_tensor_value_info(name, TensorProto.INT64, ['b', 's'])
        for name in ('input_ids', 'attention_mask')
    ]
    if rank:
        weights = numpy_helper.from_array(np.array([2.0], np.float32), 'weights')
        output = helper.make_tensor_value_info('logits', TensorProto.FLOAT, ['b', 1])
        nodes = [
            helper.make_node('Cast', ['input_ids'], ['ids'], to=TensorProto.FLOAT),
            helper.make_node('ReduceMean', ['ids'], ['sum'], axes=[1], keepdims=1),
            helper.make_node('Mul', ['sum', 'weights'], ['logits']),
        ]
        tensors = [weights]
    else:
        tensors = [numpy_helper.from_array(np.arange(3072, dtype=np.float32).reshape(3, 1024), 'weights')]
        output = helper.make_tensor_value_info('last_hidden_state', TensorProto.FLOAT, ['b', 's', 1024])
        nodes = [helper.make_node('Gather', ['weights', 'input_ids'], ['last_hidden_state'], axis=0)]
    model = helper.make_model(
        helper.make_graph(nodes, 'toy', inputs, [output], tensors),
        opset_imports=[helper.make_opsetid('', 17)],
        ir_version=8,
    )
    onnx.save_model(
        model,
        str(folder / 'model.onnx'),
        save_as_external_data=True,
        location='model.onnx_data',
        size_threshold=0,
    )
    return folder


@pytest.mark.parametrize('length', [128, 512, 1024])
def test_static_exports_preserve_weights_and_output(tmp_path, length):
    rank = length == 128
    folder = make_graph(tmp_path, rank=rank)
    weights = (folder / 'model.onnx_data').read_bytes()

    def export():
        if rank:
            return prepare_reranker.prepare(tmp_path)
        return prepare_long_profiles.prepare(tmp_path, length)

    target = export()
    assert export() == target
    assert (folder / 'model.onnx_data').read_bytes() == weights
    ids = np.ones((1, length), dtype=np.int64)
    ids[0, 0] = 2
    inputs = {'input_ids': ids, 'attention_mask': np.ones_like(ids)}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1

    def session(path):
        return ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])

    static = session(target)
    assert all(value.shape == [1, length] for value in static.get_inputs())
    (baseline,) = session(folder / 'model.onnx').run(None, inputs)
    (actual,) = static.run(None, inputs)
    np.testing.assert_array_equal(actual, baseline if rank else baseline[:, 0, :])
    target.write_bytes(b'other graph')
    with pytest.raises(FileExistsError):
        export()
    assert target.read_bytes() == b'other graph'


def test_rank_export_rejects_an_encoder(tmp_path):
    make_graph(tmp_path)
    with pytest.raises(ValueError, match='logit'):
        prepare_reranker.prepare(tmp_path)


def test_no_download_over_a_working_installation(tmp_path):
    (tmp_path / 'tokenizer.json').touch()
    with pytest.raises(FileExistsError):
        prepare_reranker.download(tmp_path)


def test_pull_reranker_uses_its_own_tokenizer_files(tmp_path, monkeypatch):
    from pathlib import Path

    from scripts import download_bge, model_download

    calls = []

    def download(repo, *, revision, local_dir, allow_patterns):
        calls.append(repo)
        assert revision == prepare_reranker.REVISION
        # The pinned ONNX export supplies a fast tokenizer, without a SentencePiece file.
        for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json'):
            (Path(local_dir) / name).write_bytes(b'{}')
        make_graph(Path(local_dir), rank=True)

    monkeypatch.setattr('huggingface_hub.snapshot_download', download)
    monkeypatch.setattr(download_bge, 'MIN_WEIGHT_BYTES', 1)
    for _ in range(2):
        root = model_download.fetch(tmp_path / 'rank', 'reranker')
        assert (root / 'onnx/model_static128.onnx').is_file()
        assert (root / 'tokenizer.json').is_file()
    assert calls == [prepare_reranker.REPOSITORY]
