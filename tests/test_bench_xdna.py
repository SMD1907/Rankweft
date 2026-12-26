"""Require that the HTTP benchmark counts only distinct, uncached inputs."""

import base64

import numpy as np
import pytest

from benchmarks import bench_xdna as bench


def test_measure_compares_usage_and_work():
    def status(count, hits=0):
        return dict(
            vectors=count,
            runs=count,
            cache_hits=hits,
            cached=0,
            xdna=dict(full=count, masked=0, prepare_ms=count, dispatch_ms=count * 90),
        )

    good = bench.summary(status(1), status(4), 3, 3072, 0.3)
    assert good['input_tokens_s'] == 10240
    assert good['dispatch_ms_per_vector'] == 90
    for bad in [status(3), status(4, 1), status(5)]:
        with pytest.raises(RuntimeError):
            bench.summary(status(1), bad, 3, 3072, 0.3)


def test_validate_response():
    vector = base64.b64encode(np.full(1024, 1 / 32, dtype='<f4').tobytes()).decode('ascii')
    reply = dict(variant=bench.PROFILE, usage=dict(prompt_tokens=7), data=[dict(index=0, embedding=vector)])
    expected = bench.embed(lambda *_: reply, ['foo'], 7)
    assert expected.shape == (1, 1024)
    with pytest.raises(RuntimeError):
        bench.embed(lambda *_: reply, ['foo'], 1024)
    reply['data'][0]['embedding'] = base64.b64encode(bytes(4096))
    with pytest.raises(RuntimeError):
        bench.embed(lambda *_: reply, ['foo'], 7)


def test_corpus_duplicates_and_inexact_lengths(monkeypatch):
    from types import SimpleNamespace

    tok = SimpleNamespace(
        encode=lambda text: SimpleNamespace(ids=[0, ord(text.lower()), 2] if text else [0, 2])
    )
    monkeypatch.setattr(bench, 'chunks', lambda *a, **kw: [(0, 0, t) for t in ('a', 'A', 'a', '', 'b')])
    assert bench.select_texts('abc', tok, 3, 2) == ['a', 'b']
    with pytest.raises(RuntimeError, match='distinct'):
        bench.select_texts('abc', tok, 3, 3)


def test_benchmark_config_is_local_and_uncached(monkeypatch):
    from hub_runtime.configuration import load_config
    from hub_runtime.runtime import create_hub
    from scripts.check_hardware import LOCAL_CONFIG

    monkeypatch.setenv('MODEL_HUB_REMOTE_EMBED_URL', 'http://example.invalid:8767')
    cfg = load_config(LOCAL_CONFIG)
    assert cfg['server']['host'] == '127.0.0.1'
    assert cfg['embeddings']['ram_cache'] == 0
    assert cfg['embeddings']['backend'] == 'npu'
    hub = create_hub(cfg)
    try:
        assert hub.embeddings.remote is None
    finally:
        hub.close()


@pytest.mark.parametrize(
    ('length', 'plan'), [(512, 'mixed'), (575, 'mixed'), (576, 'plain576'), (577, 'masked'), (1024, 'full')]
)
def test_short_benchmark_checks_actual_routes(length, plan):
    def status(n):
        xdna = dict(mixed=0, plain576=0, masked=0, full=0, prepare_ms=2, dispatch_ms=3)
        xdna[plan] = n
        return dict(xdna=xdna, runs=n, vectors=n, cached=0, cache_hits=0)

    assert bench.summary(status(0), status(3), 3, length * 3, 0.1)[plan] == 3
    with pytest.raises(RuntimeError, match='plan'):
        bench.summary(status(0), status(3), 3, (576 if length != 576 else 512) * 3, 0.1)


@pytest.mark.parametrize('short', [True, False])
def test_benchmark_rejects_dd_execution_instead_of_resident(short):
    def status(count, actual):
        xdna = dict(masked=0, full=0, resident_masked=0, prepare_ms=1, dispatch_ms=2)
        if short:
            xdna.update(mixed=0, plain576=0)
        xdna[actual] = count
        return dict(xdna=xdna, runs=count, vectors=count, cached=0, cache_hits=0)

    before = status(0, 'masked')
    good = bench.summary(before, status(1, 'resident_masked'), 1, 1023, 0.1)
    assert good['resident_masked'] == 1 and good['full'] == good['masked'] == 0
    with pytest.raises(RuntimeError, match='plan'):
        bench.summary(before, status(1, 'masked'), 1, 1023, 0.1)
