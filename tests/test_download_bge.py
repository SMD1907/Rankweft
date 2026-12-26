from pathlib import Path

import pytest

from scripts import download_bge


@pytest.mark.parametrize('graph', ['fp32', 'cpu', 'npu', 'all'])
def test_download_selects_pinned_graphs(tmp_path, monkeypatch, graph):
    requests = {}
    monkeypatch.setattr(download_bge, 'MIN_WEIGHT_BYTES', 10)

    def fetch(repo, *, revision, local_dir, allow_patterns):
        assert len(revision) == 40
        assert Path(local_dir) == tmp_path
        requests[repo] = set(allow_patterns)
        for name in allow_patterns:
            path = tmp_path / name
            path.parent.mkdir(exist_ok=True)
            with path.open('wb') as file:
                file.truncate(10 if name.endswith(('_data', '.data')) else 1)

    monkeypatch.setattr(download_bge, 'snapshot_download', fetch)
    download_bge.main([graph, '--model-dir', str(tmp_path)])
    assert 'tokenizer.json' in requests.pop('BAAI/bge-m3')
    if graph in ('fp32', 'cpu', 'all'):
        assert requests.pop('newtechstudio/bge-m3-onnx') == {'onnx/model.onnx', 'onnx/model.onnx_data'}
    if graph in ('npu', 'all'):
        assert requests.pop('amd/bge-m3-onnx') == {'bge-m3.onnx', 'bge-m3.onnx.data'}
    assert not requests


def test_reject_incomplete_download(tmp_path, monkeypatch):
    monkeypatch.setattr(download_bge, 'snapshot_download', lambda *args, **kwargs: None)
    for name in download_bge.TOKENIZER_FILES:
        (tmp_path / name).write_bytes(b'tokenizer')
    (tmp_path / 'onnx').mkdir()
    (tmp_path / 'onnx/model.onnx').write_bytes(b'graph')
    (tmp_path / 'onnx/model.onnx_data').write_bytes(b'incomplete')
    with pytest.raises(RuntimeError, match='Incomplete ONNX'):
        download_bge.main(['cpu', '--model-dir', str(tmp_path)])


def test_missing_tokenizer_in_existing_offline_directory(tmp_path, monkeypatch):
    # Hugging Face may return a non-empty local directory when it cannot connect.
    monkeypatch.setattr(download_bge, 'snapshot_download', lambda *args, **kwargs: str(tmp_path))
    monkeypatch.setenv('NPU_EMBEDDING_DIR', str(tmp_path))
    (tmp_path / 'config.json').write_text('{}')
    with pytest.raises(RuntimeError, match='tokenizer.json'):
        download_bge.main(['cpu'])
