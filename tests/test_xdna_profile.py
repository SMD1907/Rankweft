"""Exercise SDK timer reconstruction without XRT, SDK packages or model weights."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from benchmarks import bench_xdna


def capture(graphs=('full.json', 'meta.json')):
    events, frames = [], {}
    for graph in graphs:
        ids = frames[graph] = []

        def marker(kind, name, start, ids=ids):
            index = 100 + len(events)
            ids.append(index)
            events.append(dict(id=index, name=name, type=kind, op_type=kind, start=start))

        marker('subgraph', '/local/private/' + graph, True)
        marker('pdi_partition', 'pdi_partition_0', True)
        for layer in range(24):
            for op in ('query', 'key', 'value', 'context', 'proj', 'ares', 'anorm', 'up', 'down', 'res', 'y'):
                name = 'op_y' if layer == 23 and op == 'y' else f'op_L{layer}_{op}'
                if op == 'query':
                    for start in (True, False):
                        marker('layer', 'pm_load_' + name, start)
                        events[-1]['op_type'] = 'PM_LOAD'
                for start in (True, False):
                    marker('layer', name, start)
        marker('pdi_partition', 'pdi_partition_0', False)
        marker('subgraph', '/local/private/' + graph, False)
    return events, frames


def records(frames, graph, n):
    # The worker always warms up masked then full. Firmware adds inner 0..3 markers.
    rows = []
    for i, name in enumerate(['meta.json', 'full.json'] + [graph] * n):
        step = 1000 if i < 2 else 1
        for time, index in enumerate(frames[name]):
            rows.append(dict(id=index, cycle=time * step))
            if time == 10:
                rows.append(dict(id=0, cycle=time * step))
    return rows


@pytest.mark.parametrize('graph', ['full.json', 'meta.json'])
def test_timers_separate_plans_and_warmups(graph):
    from benchmarks.xdna_profile import summarize

    events, frames = capture()
    result = summarize(events, records(frames, graph, 3), graph, 3)
    assert result['cycles'] == [len(frames[graph]) - 1] * 3
    assert result['groups']['down']['mean_cycles'] == 24
    assert result['groups']['PM_LOAD']['calls_per_graph'] == 24
    assert sum(v['share_pct'] for v in result['groups'].values()) == pytest.approx(100)
    assert 'private' not in json.dumps(result)


def test_refuse_partial_out_of_order_or_mismatched_traces():
    from benchmarks.xdna_profile import summarize

    events, frames = capture()
    raw = records(frames, 'meta.json', 1)
    for invalid in (
        raw[:-1],
        raw + raw[-1:],
        raw[1:],
        raw[:-2] + raw[-2:][::-1],
        raw[:-1] + [dict(id=raw[-1]['id'], cycle=1)],
        raw[:-1] + [dict(id=raw[-1]['id'], cycle=float('nan'))],
        raw[:-1] + [dict(id=raw[-1]['id'], cycle='1000')],
        records(frames, 'full.json', 1),
    ):
        with pytest.raises(ValueError):
            summarize(events, invalid, 'meta.json', 1)
    events[-4]['name'] = 'op_L23_down'
    with pytest.raises(ValueError):
        summarize(events, raw, 'meta.json', 1)


def test_profile_uses_private_worker_and_cleans_up_on_missing_trace(tmp_path):
    from benchmarks.xdna_profile import profile_ops

    for name in ('full.json', 'meta.json', 'weights.sha256', 'offsets.txt'):
        (tmp_path / name).write_text('kept')
    original = dict(os.environ)
    with patch('benchmarks.xdna_profile.Worker') as worker:
        worker.return_value.dispatch_ns = 120
        with pytest.raises(RuntimeError, match='XRT'):
            profile_ops(tmp_path, tmp_path, [[0, 2]])
    worker.return_value.close.assert_called_once()
    folder = worker.call_args.args[1]
    env = worker.call_args.kwargs['env']
    assert Path(env['XRT_INI_PATH']).parent == folder and env['DD_ENABLE_PROFILE'] == '3'
    assert folder != tmp_path and not folder.exists()
    assert dict(os.environ) == original
    assert all(p.read_text() == 'kept' for p in tmp_path.iterdir())


def test_profile_reads_timers_only_after_exit(tmp_path):
    from benchmarks.xdna_profile import profile_ops

    events, frames = capture()
    for name in ('full.json', 'meta.json', 'weights.sha256', 'offsets.txt'):
        (tmp_path / name).write_text('kept')
    with patch('benchmarks.xdna_profile.Worker') as worker:

        def finish():
            path = worker.call_args.args[1]
            assert (path / 'full.json').read_text() == 'kept'
            (path / 'dd_timestamp_info.json').write_text(json.dumps({'events': events}))
            data = records(frames, 'meta.json', 2)
            (path / 'record_timer_ts.json').write_text(json.dumps({'record_timer_ts': data}))

        worker.return_value.close.side_effect = finish
        worker.return_value.dispatch_ns = 175000000
        target = profile_ops(tmp_path, tmp_path, [[0, 3, 2], [0, 4, 2]])
        assert target['dispatch_ms_per_vector'] == 87.5
        assert target['tokens_per_vector'] == 3
        assert target['plan'] == 'meta.json'
        assert not worker.call_args.args[1].exists()
    with pytest.raises(ValueError):
        profile_ops(tmp_path, tmp_path, [[0, 3, 2], [0, 2]])


def test_vitis_cannot_request_dynamic_dispatch_timers(monkeypatch, capsys):
    monkeypatch.setattr('sys.argv', ['bench-xdna', '--corpus', '.', '--vitis', '--profile-ops'])
    with pytest.raises(SystemExit) as exc:
        bench_xdna.main()
    assert exc.value.code == 2 and 'requires Dynamic Dispatch' in capsys.readouterr().err


def test_short_timeline_checks_all_four_warmup_graphs():
    from benchmarks.xdna_profile import summarize

    graphs = ['mixed.json', 'plain576.json', 'meta.json', 'full.json']
    events, frames = capture(graphs)
    series = [dict(id=idx, cycle=i) for plan in [*graphs, 'mixed.json'] for i, idx in enumerate(frames[plan])]
    result = summarize(events, series, 'mixed.json', 1)
    assert result['warmup_vectors'] == 4
    assert result['cycles'] == [len(frames['mixed.json']) - 1]
    with pytest.raises(ValueError):
        summarize(events, series[len(frames['mixed.json']) :], 'mixed.json', 1)
