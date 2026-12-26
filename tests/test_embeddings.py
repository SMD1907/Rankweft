"""Functional tests with a fake ONNX session; no 2.3GB model or AMD NPU required.

Tests the scheduling, shape policy, caching, dedupe and shutdown. Run the HTTP
bench on actual Ryzen hardware separately to measure real inference throughput.
"""

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest


class FakeTokenizer:
    pad_token_id = 1
    padding_side = 'right'

    def encode(self, text, add_special_tokens=True):
        return [0] + [3 + sum(map(ord, part)) % 300 for part in text.split()] + [2]

    def __call__(self, texts, **kwargs):
        return {'input_ids': [self.encode(text) for text in texts]}


class FakeSession:
    def __init__(self, static=False):
        self.static = static
        self.calls = []
        self.lock = threading.Lock()

    def get_inputs(self):
        size = [1, 512] if self.static else ['batch', 'seq']
        names = (
            ('input_ids', 'attention_mask', 'position_ids')
            if self.static
            else ('input_ids', 'attention_mask')
        )
        return [SimpleNamespace(name=name, shape=size, type='tensor(int64)') for name in names]

    def get_outputs(self):
        return [SimpleNamespace(name='last_hidden_state')]

    def get_providers(self):
        return ['CPUExecutionProvider']

    def run(self, outputs, feeds):
        rows = feeds['input_ids']
        with self.lock:
            self.calls.append(rows.shape)
        time.sleep(0.002)
        result = np.ones((len(rows), 1024), dtype=np.float32)
        result[:, 0] = np.sum(rows, axis=1) / 1000
        result[:, 1] = np.sum(feeds['attention_mask'], axis=1)
        return [result]


@pytest.fixture
def embed_lib(tmp_path, monkeypatch):
    from hub_runtime import embedding_backends, embeddings
    from hub_runtime import standalone_embeddings as module

    monkeypatch.setattr(embeddings.AutoTokenizer, 'from_pretrained', lambda *a, **k: FakeTokenizer())
    monkeypatch.setattr(
        embedding_backends, 'open_session', lambda model, cache, **kw: (FakeSession(static=True), None)
    )

    def warmup(session, report, run):
        run()
        return ['VitisAIExecutionProvider'], {'total': 200, 'npu': 180, 'cpu': 20, 'other': {}}

    monkeypatch.setattr(embedding_backends, 'verified_mixed_warmup', warmup)
    monkeypatch.setattr(embedding_backends.ort, 'InferenceSession', lambda *a, **kw: FakeSession())
    (tmp_path / 'onnx').mkdir()
    (tmp_path / 'onnx/model.onnx').write_bytes(b'fake graph')
    (tmp_path / 'bge-m3.onnx').write_bytes(b'fake npu graph')
    monkeypatch.setenv('EMBEDDING_BATCH_WAIT_MS', '25')
    monkeypatch.setenv('EMBEDDING_BATCH_SIZE', '8')
    monkeypatch.setenv('EMBEDDING_BATCH_TOKENS', '512')
    monkeypatch.setenv('EMBEDDING_MAX_TOKENS', '128')
    return module, tmp_path


def test_dynamic_batch_order_cache_and_usage(embed_lib):
    module, root = embed_lib
    model = module.BgeM3(root, 'cpu')
    try:
        texts = [f'Document part {i} with additional text' for i in range(40)]
        vectors, used = model.encode(texts)
        assert len(vectors) == 40 and all(item.shape == (1024,) for item in vectors)
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
        assert used == sum(len(model.tokenizer.encode(t)) for t in texts)
        # 40 items -> 5 runs of 8, plus one model warmup.
        assert len(model.session.calls) <= 7
        calls_before_cache = len(model.session.calls)
        copies, used2 = model.encode([texts[5], texts[5], texts[10]])
        assert len(model.session.calls) == calls_before_cache
        assert np.array_equal(copies[0], vectors[5])
        assert np.array_equal(copies[1], vectors[5])
        assert used2 == (2 * len(model.tokenizer.encode(texts[5])) + len(model.tokenizer.encode(texts[10])))
    finally:
        model.close()


def test_concurrent_calls_are_combined(embed_lib):
    module, root = embed_lib
    model = module.BgeM3(root, 'cpu')
    barrier = threading.Barrier(12)

    def call(i):
        barrier.wait(timeout=5)
        return model.encode([f'unique parallel input number {i}'])[0][0]

    try:
        with ThreadPoolExecutor(max_workers=12) as pool:
            vectors = list(pool.map(call, range(12)))
        assert len(vectors) == 12
        # A batch worker should make fewer ORT calls than HTTP requests.
        assert len(model.session.calls) - 1 < 12
    finally:
        model.close()


def test_long_inputs_queue_bound_and_unload(embed_lib):
    module, root = embed_lib
    model = module.BgeM3(root, 'cpu')
    try:
        with pytest.raises(module.InputTooLong):
            model.encode(['this ' * 1000])
        model.max_pending = 1
        with model._cond:
            model._pending[b'other'] = Future()
        with pytest.raises(module.Busy):
            model.encode(['another unique text'])
        with model._cond:
            model._pending.pop(b'other')
    finally:
        model.close()
    with pytest.raises(module.Busy):
        model.encode(['cannot accept after shutdown'])


def test_npu_static_input_is_not_oversubscribed(embed_lib, monkeypatch):
    module, root = embed_lib
    monkeypatch.setenv('EMBEDDING_MAX_TOKENS', '512')
    model = module.BgeM3(root, 'npu')
    try:
        vectors, tokens = model.encode(['short test', 'second short test'])
        assert len(vectors) == 2
        assert model.static_seq == 512
        assert model.max_batch == 1
        assert all(batch_size == 1 for batch_size, _ in model.session.calls)
        assert model.status()['providers'] == ['VitisAIExecutionProvider']
        assert model.status()['npu_assignment']['npu'] == 180
    finally:
        model.close()


def test_unload_does_not_strand_requests_during_tokenization(embed_lib):
    module, root = embed_lib
    model = module.BgeM3(root, 'cpu')
    begin = threading.Event()
    release = threading.Event()

    class SlowTokenizer(FakeTokenizer):
        def __call__(self, texts, **kwargs):
            begin.set()
            if not release.wait(3):
                raise RuntimeError('unexpected test timeout')
            return super().__call__(texts, **kwargs)

    model.tokenizer = SlowTokenizer()
    with ThreadPoolExecutor(max_workers=2) as pool:
        call = pool.submit(model.encode, ['another input that takes time to tokenize'])
        assert begin.wait(3)
        shutdown = pool.submit(model.close)
        release.set()
        vectors, count = call.result(timeout=5)
        shutdown.result(timeout=5)
    assert len(vectors) == 1 and count > 0


def test_identical_uncached_inputs_share_queue_slot(embed_lib):
    module, root = embed_lib
    model = module.BgeM3(root, 'cpu')
    model.max_pending = 1
    try:
        before = model.status()['vectors']
        vectors, tokens = model.encode(['identical text'] * 8)
        assert model.status()['vectors'] - before == 1
        assert len(vectors) == 8 and tokens == 8 * len(model.tokenizer.encode('identical text'))
    finally:
        model.close()


def test_standalone_default_context_and_token_limit_override(embed_lib, monkeypatch):
    module, root = embed_lib
    monkeypatch.delenv('EMBEDDING_MAX_TOKENS')
    model = module.BgeM3(root, 'cpu')
    try:
        assert model.max_tokens == 8192
        assert model.encode(['a ' * 600])[1] == 602
        assert model.session.calls[-1] == (1, 608)
    finally:
        model.close()


def test_standalone_padded_token_budget(embed_lib, monkeypatch):
    module, root = embed_lib
    monkeypatch.setenv('EMBEDDING_BATCH_TOKENS', '129')
    model = module.BgeM3(root, 'cpu')
    try:
        model.encode([f'{i} ' * 41 for i in range(3)])
        assert model.session.calls[1:] == [(2, 48), (1, 48)]
        assert model.status()['batched_tokens'] == 144
    finally:
        model.close()


@pytest.mark.parametrize('recorded', ['CUDAExecutionProvider', 'CPUExecutionProvider'])
def test_cuda_requires_gpu_events_and_cleans_profile(embed_lib, monkeypatch, recorded):
    import json
    from pathlib import Path

    from hub_runtime import embedding_backends as backends
    from hub_runtime.embeddings import BgeM3

    _, root = embed_lib
    cuda = 'CUDAExecutionProvider'
    session = FakeSession()
    session.get_providers = lambda: [cuda, 'CPUExecutionProvider']
    session.disable_fallback = lambda: setattr(session, 'disabled', True)

    def start(graph, *, sess_options, providers):
        assert providers[0][1]['use_tf32'] == '0'
        assert sess_options.enable_profiling
        session.profile = Path(sess_options.profile_file_prefix + '.json')
        session.profile.write_text(json.dumps([{'cat': 'Node', 'args': {'provider': recorded}}]))
        session.end_profiling = lambda: str(session.profile)
        return session

    monkeypatch.setattr(backends.ort, 'preload_dlls', lambda: None, raising=False)
    monkeypatch.setattr(backends.ort, 'get_available_providers', session.get_providers)
    monkeypatch.setattr(backends.ort, 'InferenceSession', start)
    monkeypatch.setenv('EMBEDDING_MAX_TOKENS', '1024')

    def load():
        return BgeM3(root, 'cuda', graph=root / 'cuda.onnx', token_limit=1024, settings={'cuda_tf32': 0})

    if recorded == cuda:
        engine = load()
        try:
            assert engine.status()['precision'] == 'fp32'
            assert engine.status()['providers'][0] == cuda
            assert engine.encode(['test'])[1] == 3
        finally:
            engine.close()
    else:
        with pytest.raises(RuntimeError, match='no CUDA work'):
            load()
    assert session.disabled
    assert not session.profile.parent.exists()
