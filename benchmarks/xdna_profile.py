"""Break down a local Rankweft graph using independent XRT timeline captures."""

import json
import os
import shutil
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

from hub_runtime.xdna import Worker
from hub_runtime.xdna_plans import GRAPHS, ROUTES, expected_route, has_short_plans, warmup_lengths

OPS = ('query', 'key', 'value', 'context', 'proj', 'ares', 'anorm', 'up', 'down', 'res', 'y')


def _layers(events):
    """Match the 264 Rankweft operations by name. DD can reorder Q, K and V."""
    names = {f'op_L{i}_{op}': op for i in range(24) for op in OPS}
    names['op_y'] = names.pop('op_L23_y')
    layers = []
    for i in range(2, len(events) - 2, 2):
        start, stop = events[i : i + 2]
        if (
            start['type'] != 'layer'
            or stop['type'] != 'layer'
            or not start['start']
            or stop['start']
            or start['name'] != stop['name']
            or start['op_type'] != stop['op_type']
        ):
            raise ValueError('Unpaired DD operation timers')
        label = 'PM_LOAD' if start['op_type'] == 'PM_LOAD' else names.pop(start['name'], None)
        if not label:
            raise ValueError('Unknown or repeated encoder operation')
        layers.append((i, label))
    if names:
        raise ValueError('Missing BGE-M3 operations')
    return layers


def _plans(events):
    """The STX graph has one PDI partition per plan and nested firmware markers 0..3."""
    ids = {e['id'] for e in events}
    if len(ids) != len(events) or ids.intersection(range(4)):
        raise ValueError('Ambiguous DD timer IDs')
    starts = [i for i, e in enumerate(events) if e['type'] == 'subgraph' and e['start']]
    if len(starts) not in (2, 4) or starts[0] != 0:
        raise ValueError('Expected two or four DD plans')
    plans = {}
    for start, end in zip(starts, [*starts[1:], len(events)], strict=True):
        part = events[start:end]
        if len(part) < 4 or len(part) % 2:
            raise ValueError('Incomplete DD timer map')
        for opening, closing_event, kind in (
            (part[0], part[-1], 'subgraph'),
            (part[1], part[-2], 'pdi_partition'),
        ):
            if (
                opening['type'] != kind
                or closing_event['type'] != kind
                or not opening['start']
                or closing_event['start']
                or opening['name'] != closing_event['name']
            ):
                raise ValueError('Unexpected DD partition layout')
        plans[Path(part[0]['name']).name] = ([e['id'] for e in part], _layers(part))
    if set(plans) != {GRAPHS[route] for route in ROUTES[: len(starts)]}:
        raise ValueError('Missing or unexpected DD timer map')
    return plans


def summarize(events, records, graph, count):
    plans = _plans(events)
    if count < 1 or graph not in plans:
        raise ValueError('Invalid DD sample size or plan')
    stream = iter(row for row in records if row['id'] not in range(4))
    totals, cycles = Counter(), []
    short = len(plans) == 4
    warmups = [GRAPHS[expected_route(n, short)] for n in warmup_lengths(short)]
    for i, plan in enumerate(warmups + [graph] * count):
        ids, layers = plans[plan]
        ticks = []
        for timer_id in ids:
            row = next(stream, None)
            if row is None or row['id'] != timer_id:
                raise ValueError('Incomplete or unordered XRT capture')
            cycle = row['cycle']
            if type(cycle) is not int or cycle < 0 or (ticks and cycle < ticks[-1]):
                raise ValueError('Invalid XRT cycle count')
            ticks.append(cycle)
        if i < len(warmups):
            continue
        duration = ticks[-1] - ticks[0]
        if duration <= 0:
            raise ValueError('Empty XRT interval')
        cycles.append(duration)
        totals['other'] += duration
        for offset, label in layers:
            elapsed = ticks[offset + 1] - ticks[offset]
            totals[label] += elapsed
            totals['other'] -= elapsed
    if next(stream, None) is not None:
        raise ValueError('Extra XRT timers')
    calls = Counter(label for _, label in plans[graph][1])
    groups = {
        label: dict(
            calls_per_graph=calls[label], mean_cycles=value / count, share_pct=100 * value / sum(cycles)
        )
        for label, value in totals.items()
    }
    return dict(plan=graph, warmup_vectors=len(warmups), cycles=cycles, groups=groups)


def profile_ops(root, profile, rows):
    """Return sanitized counters. Only the private child gets the tracing environment."""
    if not rows or len({len(row) for row in rows}) != 1:
        raise ValueError('Expected equal-length XDNA samples')
    length = len(rows[0])
    short = has_short_plans(profile)
    graph = GRAPHS[expected_route(length, short)]
    with tempfile.TemporaryDirectory(prefix='rankweft-xrt-') as name:
        work = Path(name).resolve()
        # The exported plans contain absolute references to the original packed weights.
        plans = [GRAPHS[route] for route in (ROUTES if short else ROUTES[:2])]
        for filename in (*plans, 'weights.sha256', 'offsets.txt'):
            shutil.copyfile(profile / filename, work / filename)
        ini = work / 'xrt.ini'
        ini.write_text('[Debug]\nml_timeline=true\n', encoding='ascii')
        env = dict(os.environ, XRT_INI_PATH=str(ini), DD_ENABLE_PROFILE='3')
        with closing(Worker(root, work, env=env)) as worker:
            for ids in rows:
                worker.run(ids)
            dispatch_ms = worker.dispatch_ns / (len(rows) * 1e6)
        # XRT writes the timeline on process exit. Never publish raw files with local paths.
        try:
            events = json.loads((work / 'dd_timestamp_info.json').read_text())['events']
            records = json.loads((work / 'record_timer_ts.json').read_text())['record_timer_ts']
            result = summarize(events, records, graph, len(rows))
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise RuntimeError(
                f'Cannot verify XRT timers. Check the SDK and rerun --profile-ops. {error}'
            ) from error
    return dict(tokens_per_vector=length, dispatch_ms_per_vector=dispatch_ms, **result)
