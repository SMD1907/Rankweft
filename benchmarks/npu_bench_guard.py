#!/usr/bin/env python3
"""Run the SDK benchmark with a 4 GiB available-memory reserve."""

import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def available():
    line = next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    return int(line.split()[1]) / 1024**2


if not os.access('/dev/accel/accel0', os.R_OK | os.W_OK):
    sys.exit('Требуется доступ к /dev/accel/accel0 на хосте Ryzen AI.')
if available() < 4:
    sys.exit('Доступно менее 4 ГиБ ОЗУ.')
mode, *arguments = sys.argv[1:]
if mode not in ('--quick-bge-512', '--quick-bge-2056', '--bench-xdna'):
    sys.exit('Unknown benchmark')
long_profile = mode == '--quick-bge-2056'
with tempfile.TemporaryDirectory(prefix='rankweft-npu-bench-') as tmp:
    ready = Path(tmp) / 'ready'
    env = os.environ.copy()
    if mode == '--bench-xdna' and '--profile-ops' in arguments:
        # Also remove private XRT captures if the memory guard kills the worker.
        env['TMPDIR'] = tmp
    if long_profile:
        env['RAGCTL_BENCH_READY'] = str(ready)
    started = time.monotonic()
    deadline = started + (900 if long_profile or mode == '--bench-xdna' else 180)
    next_message = started + 10
    phase = 'загрузка, компиляция и прогрев' if long_profile else 'тест'
    stage = None
    p = subprocess.Popen(
        [str(root / 'rankweft'), '_benchmark', mode.removeprefix('--'), *arguments],
        env=env,
        start_new_session=True,
    )
    try:
        while p.poll() is None:
            memory = available()
            if memory < 4:
                sys.exit('Тест остановлен: доступно менее 4 ГиБ ОЗУ.')
            now = time.monotonic()
            if long_profile and ready.exists():
                fields = ready.read_text().split()
                if len(fields) == 2 and fields[0] != stage:
                    stage, budget = fields
                    phase = 'инференс' if stage == 'measure' else 'проверка качества'
                    deadline = now + int(budget)
            if now >= deadline:
                sys.exit(f'Истёк тайм-аут этапа «{phase}». Результаты этапа неполные.')
            if now >= next_message:
                print(
                    f'[monitor] {phase}: {now - started:.0f} с всего, доступно {memory:.1f} ГиБ', flush=True
                )
                next_message = now + 10
            time.sleep(0.25)
        sys.exit(p.returncode)
    finally:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
