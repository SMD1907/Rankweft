#!/usr/bin/env python3
"""Show AMD XDNA sensors, busy time and XRT context activity."""

import argparse
import ctypes
import fcntl
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

ACCEL = re.compile(r'/dev/accel/accel\d+$')


def snapshot(proc):
    clients = {}
    saw_handle = False
    for task in proc.iterdir():
        if not task.name.isdecimal():
            continue
        try:
            for fd in (task / 'fd').iterdir():
                try:
                    target = str(fd.readlink())
                    if not ACCEL.fullmatch(target):
                        continue
                    saw_handle = True
                    data = (task / 'fdinfo' / fd.name).read_text()
                    fields = dict(line.split(':', 1) for line in data.splitlines() if ':' in line)
                    counter = fields.get('drm-engine-amdxdna_accel_driver', '').split()
                    client = fields.get('drm-client-id', '').strip()
                    if len(counter) != 2 or counter[1] != 'ns' or not counter[0].isdecimal() or not client:
                        continue
                    key = (fields.get('drm-pdev', target).strip(), client)
                    name = (task / 'comm').read_text().strip()
                    clients.setdefault(key, (int(counter[0]), task.name, name))
                except (OSError, ValueError):
                    continue  # Processes can exit while procfs is being read.
        except OSError:
            continue
    return clients, saw_handle


def activity(current, previous, elapsed_ns):
    for key, (busy_ns, pid, command) in current.items():
        old = previous.get(key)
        pct = 100 * (busy_ns - old[0]) / elapsed_ns if old and busy_ns >= old[0] else None
        yield pid, command, pct


def column_load():
    # Linux amdxdna UAPI: DRM_IOWR('d', DRM_COMMAND_BASE + GET_INFO, 16).
    # QUERY_SENSORS (4) returns an array of 168-byte query_sensor records.
    sensor = struct.Struct('=64s4I64s16sbB6x')
    buffer = ctypes.create_string_buffer(sensor.size * 64)
    args = bytearray(struct.pack('=IIQ', 4, len(buffer), ctypes.addressof(buffer)))
    try:
        with open('/dev/accel/accel0', 'rb', buffering=0) as device:
            fcntl.ioctl(device, 0xC0106447, args)
    except OSError:
        return {}
    _, size, _ = struct.unpack('=IIQ', args)
    if size > len(buffer) or size % sensor.size:
        return {}
    columns = {}
    for label, value, _, _, _, _, units, scale, kind in sensor.iter_unpack(buffer.raw[:size]):
        match = re.fullmatch(rb'Column (\d+) Utilization', label.split(b'\0', 1)[0])
        if match and kind == 1 and units.split(b'\0', 1)[0] == b'%':
            pct = value * 10.0**scale
            if 0 <= pct <= 100:
                columns[int(match[1])] = pct
    return columns


def parse_contexts(report):
    partition = None
    pending = None
    contexts = {}
    for line in report.splitlines():
        match = re.search(r'Partition Index\s*:\s*(\d+)', line)
        if match:
            partition, pending = int(match[1]), None
        if not line.strip().startswith('|'):
            continue
        fields = [field.strip() for field in line.strip().strip('|').split('|')]
        if len(fields) < 3:
            continue
        pid, ctx, count = fields[:3]
        if all(value.isdecimal() for value in (pid, ctx, count)):
            pending = ((partition, int(pid), int(ctx)), int(count))
        elif pending is not None and count.isdecimal():
            key, submitted = pending
            contexts[key] = submitted, int(count)
            pending = None
    return contexts


def context_rates(current, previous, seconds):
    for (partition, pid, ctx), (submitted, completed) in current.items():
        old = previous.get((partition, pid, ctx))
        delta = completed - old[1] if old and submitted >= old[0] and completed >= old[1] else None
        yield pid, ctx, max(0, submitted - completed), delta / seconds if delta is not None else None


def partitions():
    binary = shutil.which('xrt-smi') or '/opt/xilinx/xrt/bin/xrt-smi'
    device = Path('/sys/class/accel/accel0/device').resolve().name
    try:
        result = subprocess.run(
            [binary, 'examine', '--device', device, '--report', 'aie-partitions', '--batch'],
            capture_output=True,
            text=True,
            timeout=4,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f'Отчёт XRT недоступен: {exc}'
    return (result.stdout + result.stderr).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interval', type=float, default=2.0)
    parser.add_argument('--once', action='store_true', help='Read two samples and exit')
    args = parser.parse_args()
    if not 0.25 <= args.interval <= 60:
        parser.error('--interval must be between 0.25 and 60 seconds')
    proc = Path('/proc')
    previous, previous_contexts = {}, {}
    previous_time = None
    while True:
        clients, _ = snapshot(proc)
        columns = column_load()
        report = partitions()
        contexts = parse_contexts(report)
        now = time.monotonic_ns()
        if previous_time is not None or not args.once:
            if sys.stdout.isatty() and not args.once:
                print('\033[H\033[2J', end='')
            print('AMD XDNA NPU')
            if columns:
                avg = sum(columns.values()) / len(columns)
                print(f'Загрузка AIE (средняя по {len(columns)} колонкам): {avg:.0f}%')
                print('Колонки: ' + '  '.join(f'{n}: {v:.0f}%' for n, v in sorted(columns.items())))
            else:
                print('Процент AIE недоступен. Активность ниже — по счётчикам команд.')
            elapsed = now - previous_time if previous_time is not None else 1
            if contexts:
                print('PID       Контекст   Команд/с   Не завершено')
                for pid, ctx, queued, rate in context_rates(contexts, previous_contexts, elapsed / 1e9):
                    speed = '—' if rate is None else f'{rate:.1f}'
                    print(f'{pid:<9} {ctx:<10} {speed:<10} {queued}')
            elif clients:
                print('PID       Команда                  Активность клиента')
                for pid, name, pct in activity(clients, previous, elapsed):
                    value = f'{pct:.1f}%' if pct is not None else '—'
                    print(f'{pid:<9} {name[:24]:<24} {value}')
            else:
                print(report or 'XRT не вернул контексты.')
            sys.stdout.flush()
            if args.once:
                return
        previous, previous_contexts, previous_time = clients, contexts, now
        time.sleep(args.interval)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
