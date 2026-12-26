"""Refuse incomplete or mispaired resident exports before loading any NPU kernel."""

import pytest


def test_resident_export_checks_inputs_and_offsets(tmp_path, monkeypatch):
    from hub_runtime import xdna_resident as r

    monkeypatch.setattr(r, 'check_kernel', lambda path: None)
    profile, work = tmp_path / 'dd', tmp_path / 'program'
    profile.mkdir()
    work.mkdir()
    (profile / 'offsets.txt').write_text('1 2 3 4 5')
    digest = '0' * 64
    for name in r.FILES:
        (work / name).write_bytes(name.encode())
    with pytest.raises(ValueError):
        r.write_manifest(work, digest, [1, 2, 3, 4, 5])
    monkeypatch.setattr(r, 'TXN_SHA256', r.sha256(work / 'bge_1024.bin'))
    r.write_manifest(work, digest, [1, 2, 3, 4, 5])
    r.verify_resident(work, profile, digest)
    with pytest.raises(RuntimeError, match='resident'):
        r.verify_resident(work, profile, '1' * 64)
    (profile / 'offsets.txt').write_text('1 2 3 4 6')
    with pytest.raises(RuntimeError, match='resident'):
        r.verify_resident(work, profile, digest)
    (profile / 'offsets.txt').write_text('1 2 3 4 5')
    for name in r.FILES:
        (work / name).write_bytes(b'changed')
        with pytest.raises(RuntimeError, match='resident'):
            r.verify_resident(work, profile, digest)
        (work / name).write_bytes(name.encode())


def test_resident_export_pairs_weights_and_checks_transaction_first(tmp_path, monkeypatch):
    from hub_runtime import xdna_resident
    from scripts import prepare_xdna, xdna_pack

    monkeypatch.setattr(xdna_resident, 'check_kernel', lambda path: None)
    source = tmp_path / 'program'
    source.mkdir()
    for name in ('bge_1024.bin', 'bge_1024_plan.txt', 'bge_1024.xclbin'):
        (source / name).write_bytes(b'local')
    calls = []

    def pack(root, stage):
        calls.append(root)
        for name in ('blocks.bin', 'params.bin'):
            (stage / name).write_bytes(b'weights')
        return [1, 2, 3, 4, 5]

    monkeypatch.setattr(xdna_pack, 'pack', pack)
    with pytest.raises(ValueError, match='DMA'):
        prepare_xdna.export_resident(tmp_path, tmp_path / 'bad', source, '0' * 64, [1, 2, 3, 4, 5])
    assert not calls
    monkeypatch.setattr(xdna_resident, 'TXN_SHA256', xdna_resident.sha256(source / 'bge_1024.bin'))
    with pytest.raises(ValueError, match='offsets'):
        prepare_xdna.export_resident(tmp_path, tmp_path / 'wrong', source, '0' * 64, [0] * 5)
    dest = tmp_path / 'ok'
    prepare_xdna.export_resident(tmp_path, dest, source, '0' * 64, [1, 2, 3, 4, 5])
    assert (dest / 'resident.json').is_file()
    assert len(calls) == 2


def test_xclbin_checks_device_code_independently_of_container_uuid(tmp_path, monkeypatch):
    import hashlib
    import struct

    from hub_runtime import xdna_resident

    path = tmp_path / 'bge_1024.xclbin'
    data = bytearray(1024)
    data[:8] = b'xclbin2\0'
    struct.pack_into('<I', data, 448, 1)
    struct.pack_into('<I20xQQ', data, 456, 32, 512, 512)
    struct.pack_into('<II', data, 512 + 120, 1, 184)
    struct.pack_into('<II', data, 512 + 184 + 16, 16, 280)
    data[512 + 280 : 512 + 296] = b'BGE testing data'
    monkeypatch.setattr(xdna_resident, 'PDI_SHA256', hashlib.sha256(b'BGE testing data').hexdigest())
    path.write_bytes(data)
    xdna_resident.check_kernel(path)
    data[512 + 184] = 123
    path.write_bytes(data)
    xdna_resident.check_kernel(path)
    for index in (0, 448, 456, 512 + 120, 512 + 200, 512 + 281):
        invalid = data.copy()
        invalid[index] ^= 2
        path.write_bytes(invalid)
        with pytest.raises(ValueError):
            xdna_resident.check_kernel(path)
    for size in (0, 16, 448, 496, 700, 1023):
        path.write_bytes(data[:size])
        with pytest.raises(ValueError):
            xdna_resident.check_kernel(path)


def test_dynamic_dispatch_profile_flag_rejected_with_resident(monkeypatch, capsys):
    import sys

    from benchmarks import bench_xdna

    monkeypatch.setenv('RANKWEFT_XDNA_RESIDENT', '/unused')
    monkeypatch.setattr(sys, 'argv', ['bench-xdna', '--corpus', '.', '--profile-ops'])
    with pytest.raises(SystemExit) as exc:
        bench_xdna.main()
    assert exc.value.code == 2 and 'without resident XRT' in capsys.readouterr().err


def test_aie_schedule_matches_the_packer(tmp_path):
    import hashlib

    from native.aie.plan import Plan
    from scripts.xdna_pack import PLAN_SHA256

    with pytest.raises(ValueError):
        Plan(577)
    plan = Plan(1024)
    path = tmp_path / 'plan.txt'
    plan.write(path)
    data = path.read_bytes().replace(b'\r\n', b'\n')
    assert hashlib.sha256(data).hexdigest() == PLAN_SHA256
    assert len(plan.vectors) == 24 and len(plan.phases) == 1 + 24 * 8
    for layer in range(24):
        scheduled = list(plan.layer_phases(layer))
        for ph, template in zip(scheduled, plan.phases[1 + 8 * layer : 1 + 8 * (layer + 1)], strict=True):
            assert ph.get('b') == template.get('b')
            # The fused QKV projection consumes its bias one phase earlier.
            if template.get('c') == 'qs':
                assert ph['first'] == plan.vectors[layer][0]
            else:
                assert ph.get('first') == template.get('first')
