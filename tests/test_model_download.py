import sys
import threading
import time
from pathlib import Path

import pytest

from scripts import download_bge, prepare_long_profiles


@pytest.fixture
def fake_embedding_download(monkeypatch):
    calls = []

    def download(argv):
        root = Path(argv[argv.index('--model-dir') + 1])
        calls.append(root)
        root.mkdir(parents=True, exist_ok=True)
        for name in download_bge.TOKENIZER_FILES:
            (root / name).write_bytes(name.encode())
        (root / 'onnx').mkdir(exist_ok=True)
        (root / 'onnx/model.onnx').write_bytes(b'pinned graph')
        (root / 'onnx/model.onnx_data').write_bytes(b'pinned weights')

    def prepare(root, length):
        target = root / 'onnx' / f'bge-m3-b1-s{length}.onnx'
        target.write_bytes(f'profile {length}'.encode())
        return target

    monkeypatch.setattr(download_bge, 'main', download)
    monkeypatch.setattr(prepare_long_profiles, 'prepare', prepare)
    return calls


def test_pull_reuses_download_and_prepares_only_missing_profile(tmp_path, fake_embedding_download):
    from scripts.model_download import fetch

    root = tmp_path / 'model with spaces'
    fetch(root, 'embedding', lengths=(512,))
    assert (root / 'onnx/bge-m3-b1-s512.onnx').read_bytes() == b'profile 512'
    fetch(root, 'embedding', lengths=(512,))
    fetch(root, 'embedding', lengths=(1024,))
    assert (root / 'onnx/bge-m3-b1-s1024.onnx').read_bytes() == b'profile 1024'
    assert len(fake_embedding_download) == 1


def test_pull_never_overwrites_existing_model_files(tmp_path, fake_embedding_download):
    from scripts.model_download import fetch

    root = tmp_path / 'model'
    (root / 'onnx').mkdir(parents=True)
    graph = root / 'onnx/model.onnx'
    graph.write_bytes(b'user graph')
    with pytest.raises(FileExistsError, match='existing|conflict'):
        fetch(root, 'embedding', lengths=(512,))
    assert graph.read_bytes() == b'user graph'
    assert not (root / 'onnx/model.onnx_data').exists()
    assert not (root / 'tokenizer.json').exists()


def test_failed_download_leaves_model_untouched_and_retries(tmp_path, monkeypatch, fake_embedding_download):
    from scripts.model_download import fetch

    root = tmp_path / 'model'
    real_download = download_bge.main

    def fail(argv):
        real_download(argv)
        raise OSError('offline')

    monkeypatch.setattr(download_bge, 'main', fail)
    with pytest.raises(OSError, match='offline'):
        fetch(root, 'embedding', lengths=(512,))
    assert not root.exists()
    monkeypatch.setattr(download_bge, 'main', real_download)
    fetch(root, 'embedding', lengths=(512,))
    assert (root / 'onnx/bge-m3-b1-s512.onnx').is_file()
    assert len(fake_embedding_download) == 2


def test_concurrent_pulls_share_download(tmp_path, monkeypatch, fake_embedding_download):
    from scripts.model_download import fetch

    root = tmp_path / 'model'
    real_download = download_bge.main
    started = threading.Event()

    def slow(argv):
        started.set()
        time.sleep(0.1)
        real_download(argv)

    monkeypatch.setattr(download_bge, 'main', slow)
    errors = []

    def run():
        try:
            fetch(root, 'embedding', lengths=(512,))
        except Exception as exc:
            errors.append(exc)

    first = threading.Thread(target=run)
    second = threading.Thread(target=run)
    first.start()
    assert started.wait(5)
    second.start()
    first.join(timeout=5)
    second.join(timeout=5)
    assert not first.is_alive() and not second.is_alive()
    assert not errors
    assert len(fake_embedding_download) == 1


def test_concurrent_processes_share_download(tmp_path):
    import subprocess

    root = tmp_path / 'model'
    log = tmp_path / 'downloads'
    program = """
import pathlib, sys, time
from scripts import download_bge, model_download, prepare_long_profiles
root, log = map(pathlib.Path, sys.argv[1:])
def download(argv):
    stage = pathlib.Path(argv[-1])
    with log.open('a') as file:
        file.write('download\\n')
    time.sleep(0.3)
    for name in download_bge.TOKENIZER_FILES:
        (stage / name).write_bytes(name.encode())
    (stage / 'onnx').mkdir()
    (stage / 'onnx/model.onnx').write_bytes(b'graph')
    (stage / 'onnx/model.onnx_data').write_bytes(b'weights')
def prepare(stage, length):
    (stage / 'onnx' / f'bge-m3-b1-s{length}.onnx').write_bytes(b'profile')
download_bge.main = download
prepare_long_profiles.prepare = prepare
model_download.fetch(root, 'embedding', lengths=(512,))
"""
    cwd = Path(__file__).resolve().parents[1]
    processes = [
        subprocess.Popen(
            [sys.executable, '-c', program, str(root), str(log)],
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    try:
        for process in processes:
            _, stderr = process.communicate(timeout=15)
            assert process.returncode == 0, stderr
        assert log.read_text().splitlines() == ['download']
        assert (root / 'onnx/bge-m3-b1-s512.onnx').read_bytes() == b'profile'
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=5)


@pytest.mark.skipif(sys.platform == 'win32', reason='POSIX signal handling')
def test_termination_cleans_its_staging_directory(tmp_path):
    import select
    import signal
    import subprocess

    root = tmp_path / 'model'
    program = """
import time
from scripts import model_download
def download(stage, family):
    (stage / 'partial').write_text('partial')
    print('ready', flush=True)
    while True:
        time.sleep(1)
model_download.download_to = download
model_download.main()
"""
    process = subprocess.Popen(
        [sys.executable, '-c', program, 'embedding', '--model-dir', str(root)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready, _, _ = select.select([process.stdout], [], [], 5)
        assert ready and process.stdout.readline().strip() == 'ready'
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=5) != 0
        assert not root.exists()
        assert not list(tmp_path.glob('.model.rankweft-*'))
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=5)


def test_pull_rejects_empty_cached_files(tmp_path, fake_embedding_download):
    from scripts.model_download import fetch

    root = fetch(tmp_path / 'embeddings', 'embedding', lengths=(512,))
    tokenizer = root / 'tokenizer.json'
    tokenizer.write_bytes(b'')
    with pytest.raises(RuntimeError, match='tokenizer.json'):
        fetch(root, 'embedding', lengths=(512,))
    assert not tokenizer.read_bytes()
    assert len(fake_embedding_download) == 1
