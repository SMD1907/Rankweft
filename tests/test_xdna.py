"""Check the optional worker contract without the AMD runtime or model files."""

import hashlib
import struct
import threading
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from hub_runtime.embedding_manager import EmbeddingHub


def model(tmp_path, monkeypatch):
    weights = tmp_path / 'onnx/model.onnx_data'
    weights.parent.mkdir()
    weights.write_bytes(b'local-weights')
    profile = tmp_path / 'npu'
    profile.mkdir()
    for name in ('meta.json', 'full.json', 'offsets.txt', 'tokenizer.json', 'tokenizer-digests.json'):
        (profile / name).touch()
    (profile / 'weights.sha256').write_text(hashlib.sha256(weights.read_bytes()).hexdigest())
    monkeypatch.setenv('RANKWEFT_XDNA_PROFILE', str(profile))
    from hub_runtime import embedding_manager

    monkeypatch.setattr(embedding_manager, 'XDNA_RUNNER', Path('/bin/true'))
    return profile


def test_opt_in_only_affects_local_1024(tmp_path, monkeypatch):
    monkeypatch.delenv('RANKWEFT_XDNA_PROFILE', raising=False)
    hub = EmbeddingHub(root=tmp_path)
    assert hub.catalog()['bge-m3:cls1024'].engine == 'optimized'
    profile = model(tmp_path, monkeypatch)
    hub = EmbeddingHub(root=tmp_path)
    assert hub.catalog()['bge-m3:cls512'].engine == 'optimized'
    assert EmbeddingHub(root=tmp_path, backend='cuda').catalog()['bge-m3:cls1024'].engine == 'onnx'
    entry = hub.catalog()['bge-m3:cls1024']
    assert entry.engine == 'xdna'
    assert Path(entry.graph) == profile / 'meta.json'
    (profile / 'full.json').unlink()
    assert not hub.catalog()['bge-m3:cls1024'].available


def test_mixed_weights_refused_before_process_start(tmp_path, monkeypatch):
    from hub_runtime.xdna import verify_weights

    profile = model(tmp_path, monkeypatch)
    verify_weights(tmp_path, profile)
    (tmp_path / 'onnx/model.onnx_data').write_bytes(b'wrong')
    with pytest.raises(RuntimeError, match='SHA-256'):
        verify_weights(tmp_path, profile)


@pytest.mark.parametrize('bad', [0, 3, np.nan, np.inf])
def test_bad_output(bad):
    from hub_runtime.xdna import unpack_response

    with pytest.raises(RuntimeError):
        unpack_response(struct.pack('<QQ1024f', 1, 2, bad, *([0] * 1023)))


def test_partial_protocol_reads_and_eof():
    import os

    from hub_runtime.xdna import read_exact

    read, write = os.pipe()
    try:
        os.write(write, b'prefix')
        assert read_exact(read, 6, 1) == b'prefix'
        with pytest.raises(TimeoutError):
            read_exact(read, 1, 0.01)
        os.close(write)
        write = None
        with pytest.raises(RuntimeError, match='closed'):
            read_exact(read, 4, 1)
    finally:
        if write is not None:
            os.close(write)
        os.close(read)


def test_queue_and_shutdown(tmp_path, monkeypatch):
    from hub_runtime import xdna

    model(tmp_path, monkeypatch)
    with (
        patch.object(xdna, 'FrozenTokenizer') as tok,
        patch.object(xdna, 'Worker') as worker,
    ):
        tok.return_value.pad_token_id = 1
        tok.return_value.return_value = {'input_ids': [[0, 42, 2]]}
        instance = worker.return_value
        instance.process.poll.return_value = None
        instance.resident = False
        instance.run.return_value = np.ones(1024, dtype=np.float32) / 32
        closed = threading.Event()
        instance.close.side_effect = closed.set
        manager = EmbeddingHub(root=tmp_path)
        with manager.use('bge-m3:cls1024', autoload=True) as engine:
            vectors, used = engine.encode(['abc', 'abc'])
            assert len(vectors) == 2 and used == 6
            assert engine.status()['vectors'] == 1
            assert engine.status()['providers'] == ['AMD Dynamic Dispatch']
            instance.run.assert_called_once_with([0, 42, 2])
        manager.close()
        assert closed.wait(2)
        instance.close.assert_called_once()


def frame(prep=100, dispatch=200):
    return struct.pack('<QQ1024f', prep, dispatch, 1, *([0] * 1023))


def test_both_warmups_require_npu_evidence_and_live_process(tmp_path, monkeypatch):
    from hub_runtime import xdna

    profile = model(tmp_path, monkeypatch)
    with (
        patch.object(xdna.subprocess, 'Popen') as start,
        patch.object(xdna, 'read_exact', side_effect=[b'RWD1', frame(), frame()]),
        patch.object(xdna, 'npu_time', side_effect=[0, 5, 5, 5]),
    ):
        with pytest.raises(RuntimeError, match='NPU activity'):
            xdna.Worker(tmp_path, profile)
        start.return_value.wait.assert_called_once()


def test_protocol_and_no_replay_after_failure(tmp_path, monkeypatch):
    from hub_runtime import xdna

    profile = model(tmp_path, monkeypatch)
    with (
        patch.object(xdna.subprocess, 'Popen') as start,
        patch.object(
            xdna, 'read_exact', side_effect=[b'RWD1', frame(), frame(), frame(), frame(), TimeoutError]
        ),
        patch.object(xdna, 'npu_time', side_effect=[0, 5, 5, 8]),
    ):
        child = start.return_value
        child.poll.return_value = None
        worker = xdna.Worker(tmp_path, profile)
        for wrong in ([], [0], [1, 2], [0, -5, 2], [0, 250002, 2], [0] * 1024 + [2]):
            with pytest.raises(ValueError):
                worker.run(wrong)
        assert worker.full == worker.masked == 0
        assert worker.run([0, 1, 2])[0] == 1
        child.stdin.write.assert_called_with(struct.pack('<4I', 3, 0, 1, 2))
        worker.run([0] * 1023 + [2])
        assert (worker.full, worker.masked, worker.prep_ns, worker.dispatch_ns) == (1, 1, 200, 400)
        with pytest.raises(TimeoutError):
            worker.run([0, 2])
        child.poll.return_value = 1
        with pytest.raises(RuntimeError):
            worker.run([0, 2])
        child.wait.assert_called_once()
        start.assert_called_once()
        assert child.stdin.write.call_count == 5


def test_dead_worker_does_not_report_ready(tmp_path, monkeypatch):
    from hub_runtime import xdna

    model(tmp_path, monkeypatch)
    with (
        patch.object(xdna, 'FrozenTokenizer') as tok,
        patch.object(xdna, 'Worker') as start,
    ):
        tok.return_value.pad_token_id = 1
        child = start.return_value.process
        child.poll.return_value = None
        manager = EmbeddingHub(root=tmp_path)
        try:
            with manager.use('bge-m3:cls1024', autoload=True):
                assert manager.status()['loaded'] == 'bge-m3:cls1024'
            child.poll.return_value = 1
            assert manager.status()['loaded'] is None
            assert manager.status()['state'] != 'ready'
        finally:
            manager.close()


def test_saved_tokenizer_keeps_ids_and_refuses_changed_sources(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    from hub_runtime.xdna_tokenizer import FrozenTokenizer, save_tokenizer

    raw = Tokenizer(
        models.WordLevel({'<s>': 0, '<pad>': 1, '</s>': 2, 'строка': 3, 'b': 4, '?': 5}, unk_token='?')
    )
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    raw.post_processor = processors.TemplateProcessing(
        single='<s> $A </s>', special_tokens=[('<s>', 0), ('</s>', 2)]
    )
    raw.enable_truncation(3)
    raw.enable_padding(length=4, pad_id=1)
    raw.save(str(tmp_path / 'tokenizer.json'))
    target = tmp_path / 'profile'
    target.mkdir()
    with patch('transformers.AutoTokenizer.from_pretrained') as load:
        load.return_value.backend_tokenizer = raw
        save_tokenizer(tmp_path, target)
    frozen = FrozenTokenizer(tmp_path, target)
    assert frozen.pad_token_id == 1
    assert frozen(['строка  b  ', 'b', '?'])['input_ids'] == [[0, 3, 4, 2], [0, 4, 2], [0, 5, 2]]
    (tmp_path / 'tokenizer.json').write_text('changed')
    with pytest.raises(RuntimeError, match='tokenizer'):
        FrozenTokenizer(tmp_path, target)


def test_short_profile_requires_both_plans(tmp_path, monkeypatch):
    from hub_runtime import xdna

    profile = model(tmp_path, monkeypatch)
    catalog = EmbeddingHub(root=tmp_path)
    (profile / 'mixed.json').touch()
    assert not catalog.catalog()['bge-m3:cls1024'].available
    with patch.object(xdna.subprocess, 'Popen') as start:
        with pytest.raises(RuntimeError, match='mixed.json'):
            xdna.Worker(tmp_path, profile)
        start.assert_not_called()
    (profile / 'plain576.json').touch()
    assert catalog.catalog()['bge-m3:cls1024'].available


@pytest.mark.parametrize('resident', [False, True])
def test_new_worker_routes_and_rejects_mismatches(tmp_path, monkeypatch, resident):
    from hub_runtime import xdna

    profile = model(tmp_path, monkeypatch)
    for name in ('mixed.json', 'plain576.json'):
        (profile / name).touch()

    def reply(plan):
        return struct.pack('<QQi1024f', 1, 2, plan, 1, *([0] * 1023))

    env = {'RANKWEFT_XDNA_RESIDENT': str(tmp_path)} if resident else {}
    replies = [b'RWR4' if resident else b'RWD4']
    masked = 4 if resident else 0
    replies.extend(reply(i) for i in [2, 3, masked, 1, 2, 2, 3, masked, masked, 1, 1])
    with (
        patch.object(xdna, 'verify_resident') as verify,
        patch.object(xdna.subprocess, 'Popen') as start,
        patch.object(xdna, 'read_exact', side_effect=replies),
        patch.object(xdna, 'npu_time', side_effect=range(8)),
    ):
        child = start.return_value
        child.poll.return_value = None
        worker = xdna.Worker(tmp_path, profile, env=env)
        assert verify.call_count == int(resident)
        mask = 'resident_masked' if resident else 'masked'
        assert worker.warmed == {'mixed': 1, 'plain576': 1, mask: 1, 'full': 1}
        for n in (2, 575, 576, 577, 1023, 1024):
            assert worker.run([0] * (n - 1) + [2])[0] == 1
        assert worker.counts == {'mixed': 2, 'plain576': 1, 'masked': 0, 'full': 1, **{mask: 2}}
        assert (worker.prep_ns, worker.dispatch_ns) == (6, 12)
        with pytest.raises(RuntimeError, match='plan'):
            worker.run([0, 2])
        child.wait.assert_called_once()
        assert child.stdin.write.call_count == 11


def test_resident_refuses_old_worker(tmp_path, monkeypatch):
    from hub_runtime import xdna

    profile = model(tmp_path, monkeypatch)
    with (
        patch.object(xdna, 'verify_resident'),
        patch.object(xdna.subprocess, 'Popen') as start,
        patch.object(xdna, 'read_exact', return_value=b'RWD1'),
        pytest.raises(RuntimeError, match='protocol'),
    ):
        xdna.Worker(tmp_path, profile, env={'RANKWEFT_XDNA_RESIDENT': str(tmp_path)})
    start.return_value.stdin.write.assert_not_called()
    start.return_value.wait.assert_called_once()


def test_resident_without_short_plans_still_masks_long_sequences(tmp_path, monkeypatch):
    from hub_runtime import xdna

    profile = model(tmp_path, monkeypatch)

    def reply(route):
        return struct.pack('<QQi1024f', 1, 2, route, 1, *([0] * 1023))

    frames = [b'RWR1'] + [reply(i) for i in [0, 4, 1, 0, 4, 4, 1]]
    with (
        patch.object(xdna, 'verify_resident'),
        patch.object(xdna.subprocess, 'Popen') as start,
        patch.object(xdna, 'read_exact', side_effect=frames),
        patch.object(xdna, 'npu_time', side_effect=range(6)),
    ):
        start.return_value.poll.return_value = None
        worker = xdna.Worker(tmp_path, profile, env={'RANKWEFT_XDNA_RESIDENT': str(tmp_path)})
        assert worker.warmed == dict(masked=1, resident_masked=1, full=1)
        for n in (576, 577, 1023, 1024):
            assert worker.run([0] * (n - 1) + [2])[0] == 1
        assert worker.counts == dict(masked=1, resident_masked=2, full=1)
        worker.close()
