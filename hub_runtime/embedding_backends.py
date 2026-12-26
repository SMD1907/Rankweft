"""Construct an embedding session and verify its first real inference before use."""

import json
import os
import tempfile
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import onnxruntime as ort

from .configuration import EMBEDDING_LIMITS
from .npu_runtime import open_session, verified_mixed_warmup


@dataclass(frozen=True)
class Backend:
    session: ort.InferenceSession
    graph: Path
    warmup: Callable[[Callable[[], object]], tuple[list[str], dict | None]]


def _env_int(key, default, minimum=0, maximum=1_000_000):
    result = int(os.environ.get(key, default))
    if not minimum <= result <= maximum:
        raise ValueError(f'{key}: expected {minimum}..{maximum}')
    return result


def option(settings, key, default):
    low, high = EMBEDDING_LIMITS[key]
    if key in settings:
        return settings[key]
    return _env_int('EMBEDDING_' + key.upper(), default, low, high)


def _npu(root, graph, settings):
    candidate = graph or os.environ.get('EMBEDDING_NPU_GRAPH')
    # The AMD-provided static BGE-M3 ONNX export is named bge-m3.onnx.
    model = Path(candidate).expanduser().resolve() if candidate else root / 'bge-m3.onnx'
    print(f'[embeddings] loading NPU graph: {model}', flush=True)
    # BGE-M3 may have CPU-only ops; allow hybrid graph partitioning,
    # but verify non-zero NPU assignment and NPU execution on warmup.
    cache_dir = settings.get('cache_dir') or os.getenv('MODEL_HUB_CACHE_DIR') or root / 'cache'
    session, report = open_session(model, Path(cache_dir), allow_cpu_ops=True)
    print('[embeddings] NPU ONNX session loaded', flush=True)
    return Backend(session, model, partial(verified_mixed_warmup, session, report))


def _cpu_warmup(run):
    run()
    return ['CPUExecutionProvider'], None


def _cpu(root):
    candidates = (root / 'onnx' / 'model.onnx', root / 'model.onnx', root / 'bge-m3-dynamic.onnx')
    model = next((path for path in candidates if path.is_file()), None)
    if model is None:
        raise FileNotFoundError(f'No BGE-M3 FP32 ONNX model under {root}. Run ./install.sh --download-fp32')
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Ryzen AI 9 365 has 10 CPU cores. Tune using bench_embeddings.py.
    options.intra_op_num_threads = _env_int(
        'EMBEDDING_CPU_THREADS', min(10, max(1, (os.cpu_count() or 16) // 2)), 1, 128
    )
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_mem_pattern = True
    options.add_session_config_entry(
        'session.intra_op.allow_spinning', os.environ.get('EMBEDDING_CPU_SPIN', '0')
    )
    options.add_session_config_entry('session.prepack.enable_parallel', '1')
    session = ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])
    return Backend(session, model, _cpu_warmup)


def _cuda_warmup(session, run):
    try:
        run()
    finally:
        profile = Path(session.end_profiling())
    events = json.loads(profile.read_text(encoding='utf-8'))
    if not any(
        event.get('cat') == 'Node' and event.get('args', {}).get('provider') == 'CUDAExecutionProvider'
        for event in events
    ):
        raise RuntimeError('BGE-M3 warmup recorded no CUDA work')
    return session.get_providers(), None


def _cuda(model, settings, folder):
    try:
        ort.preload_dlls()
        if 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('CUDAExecutionProvider is missing')
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(folder) / 'warmup')
        tf32 = option(settings, 'cuda_tf32', 1)
        session = ort.InferenceSession(
            str(model),
            sess_options=options,
            providers=[
                ('CUDAExecutionProvider', {'use_tf32': str(tf32), 'cudnn_conv_algo_search': 'HEURISTIC'}),
                'CPUExecutionProvider',
            ],
        )
        session.disable_fallback()
        providers = session.get_providers()
        if providers[0] != 'CUDAExecutionProvider':
            raise RuntimeError(f'CUDA session was not created: {providers}')
    except (AttributeError, OSError, RuntimeError) as exc:
        raise RuntimeError(
            f'CUDA startup failed for {model}: {exc}. Check Windows driver, CUDA/cuDNN DLLs and onnxruntime-gpu'
        ) from exc

    return Backend(session, model, partial(_cuda_warmup, session))


@contextmanager
def open_backend(name, root, graph, settings):
    """Scope CUDA profiling files to startup, including failed shape validation."""
    if name == 'npu':
        yield _npu(root, graph, settings)
    elif name == 'cpu':
        yield _cpu(root)
    elif name == 'cuda':
        with tempfile.TemporaryDirectory(prefix='rankweft-cuda-') as folder:
            yield _cuda(Path(graph), settings, folder)
    else:
        raise ValueError('Expected an embedding backend of cpu, npu or cuda')
