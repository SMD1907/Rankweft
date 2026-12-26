"""Verified VitisAI placement. Both BGE models opt into mixed partitions.

The strict path remains available to callers. Neither mode retries a failed
execution on a different provider.
"""

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import onnxruntime as ort

VITIS = 'VitisAIExecutionProvider'
CPU = 'CPUExecutionProvider'
REPORT = 'vitisai_ep_report.json'


def require_npu():
    if not os.access('/dev/accel/accel0', os.R_OK | os.W_OK):
        raise RuntimeError('Сессии недоступен /dev/accel/accel0')
    if VITIS not in ort.get_available_providers():
        raise RuntimeError(f'В окружении отсутствует {VITIS}')


def assignment_stats(report):
    """Read VitisAI's operator report; a provider list alone proves nothing."""
    try:
        entries = json.loads(Path(report).read_text(encoding='utf-8'))['deviceStat']
        counts = {entry['name']: int(entry['nodeNum']) for entry in entries}
        total = counts.pop('all')
        npu = sum(counts.pop(name, 0) for name in ('VAIML', 'NPU', 'DPU'))
        cpu = counts.pop('CPU', 0)
        if total <= 0 or any(value < 0 for value in (total, npu, cpu, *counts.values())):
            raise ValueError('invalid operator counts')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f'Не удалось проверить отчёт Vitis AI: {report}') from exc
    return {'total': total, 'npu': npu, 'cpu': cpu, 'other': counts}


def verify_assignment(report):
    """Strict placement verification: no CPU-assigned nodes allowed."""
    stats = assignment_stats(report)
    if stats['npu'] != stats['total'] or stats['cpu'] or any(stats['other'].values()):
        raise RuntimeError(
            f'Граф назначен NPU не полностью: NPU={stats["npu"]}/{stats["total"]}, '
            f'CPU={stats["cpu"]}, {stats["other"]}. Отчёт: {report}'
        )
    return stats


def verify_mixed_assignment(report):
    """Allow CPU nodes, but require demonstrated NPU assignment."""
    stats = assignment_stats(report)
    if stats['npu'] < 1:
        raise RuntimeError(f'Граф не ускоряется на NPU: назначено 0/{stats["total"]} узлов. Отчёт: {report}')
    if stats['npu'] + stats['cpu'] + sum(stats['other'].values()) != stats['total']:
        print(f'[npu] note: reported node categories do not sum to total: {stats}', flush=True)
    return stats


def open_session(model: Path, cache: Path, *, allow_cpu_ops=False):
    """Create an ORT session. Strict NPU placement by default.

    allow_cpu_ops controls graph partitioning, NOT runtime retry/fallback on
    provider errors. Keeping these separate avoids silently turning an NPU
    benchmark into a CPU-only benchmark.
    """
    require_npu()
    if not model.is_file():
        raise RuntimeError(f'Не найдена ONNX-модель: {model}')
    cache.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with model.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(block)
    for weights in sorted(model.parent.glob(f'{model.stem}*.data')) + sorted(
        model.parent.glob('*.onnx_data')
    ):
        stat = weights.stat()
        digest.update(f'{weights.name}:{stat.st_size}:{stat.st_mtime_ns}'.encode())
    policy = 'npu-mixed' if allow_cpu_ops else 'npu-only'
    key = f'{model.stem}-{policy}-{digest.hexdigest()[:16]}'
    if os.getenv('MODEL_HUB_REQUIRE_CACHE') == '1' and not (cache / key / (key + '.rai')).is_file():
        raise RuntimeError(f'Нет скомпилированного профиля {key}; короткий тест остановлен.')
    os.environ['XLNX_ONNX_EP_REPORT_FILE'] = REPORT
    options = ort.SessionOptions()
    if not allow_cpu_ops:
        options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
    options.enable_profiling = True
    options.profile_file_prefix = str(cache / key)
    started = time.monotonic()
    print(f'[npu] creating ONNX session ({policy}); first compilation can be long', flush=True)
    providers = [VITIS, CPU] if allow_cpu_ops else [VITIS]
    provider_options = [
        {
            'cache_dir': str(cache),
            'cache_key': key,
            'enable_cache_file_io_in_mem': '0',
        }
    ] + ([{}] if allow_cpu_ops else [])

    # Periodic progress during the blocking native ORT compile; no timeout.
    stop = threading.Event()
    progress_sec = int(os.environ.get('EMBEDDING_NPU_PROGRESS_SEC', '15')) if allow_cpu_ops else 0
    if progress_sec < 0:
        raise ValueError('EMBEDDING_NPU_PROGRESS_SEC must be nonnegative')
    if progress_sec:

        def progress():
            while not stop.wait(progress_sec):
                print(
                    f'[npu] ONNX session initialization in progress: '
                    f'{time.monotonic() - started:.0f}s elapsed',
                    flush=True,
                )

        threading.Thread(target=progress, daemon=True, name='npu-startup-progress').start()
    try:
        session = ort.InferenceSession(
            str(model),
            sess_options=options,
            providers=providers,
            enable_fallback=False,
            provider_options=provider_options,
        )
    finally:
        stop.set()
    print(f'[npu] session created in {time.monotonic() - started:.1f}s', flush=True)
    session.disable_fallback()  # no silent provider retry if inference itself fails
    if VITIS not in session.get_providers():
        raise RuntimeError(f'{model.name}: {VITIS} не инициализировался')
    return session, cache / key / REPORT


def _finish_profiling(session):
    profile = Path(session.end_profiling())
    try:
        events = json.loads(profile.read_text(encoding='utf-8'))
    finally:
        profile.unlink(missing_ok=True)
    return {
        event['args']['provider']
        for event in events
        if event.get('cat') == 'Node' and event.get('args', {}).get('provider')
    }


def verified_warmup(session, report, run):
    """Strict placement check: all nodes and runtime events on NPU."""
    try:
        verify_assignment(report)
        run()
    finally:
        providers = _finish_profiling(session)
    if providers != {VITIS}:
        raise RuntimeError(f'Профиль прогрева не подтверждает NPU: {sorted(providers)}')
    return sorted(providers)


def verified_mixed_warmup(session, report, run):
    """Mixed placement check: allow CPU operations but require actual NPU work."""
    try:
        stats = verify_mixed_assignment(report)
        run()
    finally:
        providers = _finish_profiling(session)
    if VITIS not in providers:
        raise RuntimeError(f'Граф не выполнялся на NPU; профиль: {sorted(providers)}')
    print(
        f'[npu] assignment: NPU={stats["npu"]}/{stats["total"]}, '
        f'CPU={stats["cpu"]}, other={stats["other"]}; '
        f'warmup providers={sorted(providers)}',
        flush=True,
    )
    return sorted(providers), stats
