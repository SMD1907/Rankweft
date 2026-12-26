"""Simulated ORT tests for strict vs mixed BGE-M3 execution policy.

Does not claim the 2.3GB graph is supported by a real Ryzen AI NPU.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    ort = ModuleType('onnxruntime')
    calls = []

    class Options:
        def __init__(self):
            self.entries = {}
            self.enable_profiling = False
            self.profile_file_prefix = None

        def add_session_config_entry(self, key, value):
            self.entries[key] = value

    class Session:
        def __init__(self, model, *, sess_options, providers, provider_options, enable_fallback):
            calls.append(
                {
                    'model': model,
                    'options': sess_options,
                    'providers': providers,
                    'provider_options': provider_options,
                    'enable_fallback': enable_fallback,
                }
            )

        def get_providers(self):
            return calls[-1]['providers']

        def disable_fallback(self):
            calls[-1]['fallback_disabled'] = True

        def end_profiling(self):
            return str(profile_file)

    ort.SessionOptions = Options
    ort.InferenceSession = Session
    monkeypatch.setitem(sys.modules, 'onnxruntime', ort)
    path = Path(__file__).resolve().parents[1] / 'hub_runtime' / 'npu_runtime.py'
    spec = importlib.util.spec_from_file_location('_npu_runtime_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'require_npu', lambda: None)
    monkeypatch.setenv('EMBEDDING_NPU_PROGRESS_SEC', '0')
    profile_file = tmp_path / 'test-ort-profile.json'
    yield module, calls, profile_file
    profile_file.unlink(missing_ok=True)


def test_strict_mode_remains_npu_only(runtime, tmp_path):
    module, calls, _ = runtime
    model = tmp_path / 'old-reranker.onnx'
    model.write_bytes(b'reranker graph')
    session, report = module.open_session(model, tmp_path / 'cache')
    assert calls[-1]['providers'] == ['VitisAIExecutionProvider']
    assert calls[-1]['options'].entries['session.disable_cpu_ep_fallback'] == '1'
    assert calls[-1]['enable_fallback'] is False
    assert calls[-1]['fallback_disabled']
    assert 'npu-only' in str(report)


def test_embedding_allows_cpu_graph_nodes_but_no_provider_retry(runtime, tmp_path):
    module, calls, _ = runtime
    model = tmp_path / 'bge-m3.onnx'
    model.write_bytes(b'bge graph')
    session, report = module.open_session(model, tmp_path / 'cache', allow_cpu_ops=True)
    assert calls[-1]['providers'] == ['VitisAIExecutionProvider', 'CPUExecutionProvider']
    assert 'session.disable_cpu_ep_fallback' not in calls[-1]['options'].entries
    assert calls[-1]['enable_fallback'] is False
    assert calls[-1]['fallback_disabled']
    assert calls[-1]['provider_options'][-1] == {}
    assert 'npu-mixed' in str(report)


def test_allocation_requires_real_npu_ops_and_strict_rejects_cpu(runtime, tmp_path):
    module, calls, _ = runtime
    report = tmp_path / 'report.json'
    report.write_text(
        json.dumps(
            {
                'deviceStat': [
                    {'name': 'all', 'nodeNum': 400},
                    {'name': 'CPU', 'nodeNum': 2},
                    {'name': 'NPU', 'nodeNum': 398},
                ]
            }
        ),
        encoding='utf-8',
    )
    stats = module.verify_mixed_assignment(report)
    assert stats['npu'] == 398 and stats['cpu'] == 2
    with pytest.raises(RuntimeError, match='не полностью'):
        module.verify_assignment(report)
    report.write_text(
        json.dumps({'deviceStat': [{'name': 'all', 'nodeNum': 400}, {'name': 'CPU', 'nodeNum': 400}]}),
        encoding='utf-8',
    )
    with pytest.raises(RuntimeError, match='0/400'):
        module.verify_mixed_assignment(report)


def test_warmup_requires_vitisai_in_real_ort_profile(runtime, tmp_path):
    module, calls, profile = runtime
    report = tmp_path / 'report.json'
    report.write_text(
        json.dumps(
            {
                'deviceStat': [
                    {'name': 'all', 'nodeNum': 6},
                    {'name': 'CPU', 'nodeNum': 1},
                    {'name': 'VAIML', 'nodeNum': 5},
                ]
            }
        ),
        encoding='utf-8',
    )
    model = tmp_path / 'model.onnx'
    model.write_bytes(b'graph')
    session, _ = module.open_session(model, tmp_path / 'cache', allow_cpu_ops=True)
    profile.write_text(
        json.dumps([{'cat': 'Node', 'args': {'provider': 'CPUExecutionProvider'}}]), encoding='utf-8'
    )
    with pytest.raises(RuntimeError, match='не выполнялся на NPU'):
        module.verified_mixed_warmup(session, report, lambda: None)
    profile.write_text(
        json.dumps(
            [
                {'cat': 'Node', 'args': {'provider': 'CPUExecutionProvider'}},
                {'cat': 'Node', 'args': {'provider': 'VitisAIExecutionProvider'}},
            ]
        ),
        encoding='utf-8',
    )
    providers, stats = module.verified_mixed_warmup(session, report, lambda: None)
    assert providers == ['CPUExecutionProvider', 'VitisAIExecutionProvider']
    assert stats['npu'] == 5
