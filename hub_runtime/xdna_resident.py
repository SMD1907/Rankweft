"""Verify the locally compiled program against the source weights and the audited DMA schedule."""

import hashlib
import json
import struct

TXN_SHA256 = '48b784d501b291488eb4f14b9fbba56932f94ff0e43553f13f243cb35d740f46'
PDI_SHA256 = 'aa260f11e2866e33e30b6a8116593d47b6014a0743d9458fe172d69a87d2afd6'
FILES = ('bge_1024.bin', 'bge_1024.xclbin', 'bge_1024_plan.txt', 'blocks.bin', 'params.bin')


def sha256(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Expected a regular file for {path.name}')
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check_kernel(path):
    """Match the AIE program inside a local XCLBIN, ignoring per-build UUIDs and timestamps."""
    # Strix XRT 2.27 xrt/detail/xclbin.h: axlf, axlf_section_header, aie_partition, aie_pdi.
    if not 496 <= path.stat().st_size <= 4 * 1024**2:
        raise ValueError('Unexpected XCLBIN length')
    data = path.read_bytes()
    if data[:8] != b'xclbin2\0':
        raise ValueError('Expected an XCLBIN2 container')
    try:
        (sections,) = struct.unpack_from('<I', data, 448)
        if not 1 <= sections <= 64:
            raise ValueError('Unexpected XCLBIN section count')
        entries = [struct.unpack_from('<I20xQQ', data, 456 + 40 * i) for i in range(sections)]
        if any(off < 456 + sections * 40 or off + n > len(data) for _, off, n in entries):
            raise ValueError('Invalid XCLBIN section bounds')
        [(offset, length)] = [(off, n) for kind, off, n in entries if kind == 32]
        section = data[offset : offset + length]
        if len(section) != length:
            raise ValueError('Truncated AIE partition')
        count, pdi = struct.unpack_from('<II', section, 120)
        size, start = struct.unpack_from('<II', section, pdi + 16)
        image = section[start : start + size]
        if count != 1 or len(image) != size or hashlib.sha256(image).hexdigest() != PDI_SHA256:
            raise ValueError('Unexpected AIE2P program image')
    except struct.error as exc:
        raise ValueError('Truncated XCLBIN metadata') from exc


def _manifest(directory, digest, offsets):
    files = {name: sha256(directory / name) for name in FILES}
    if files['bge_1024.bin'] != TXN_SHA256:
        raise ValueError('Unknown AIE2P DMA schedule')
    check_kernel(directory / 'bge_1024.xclbin')
    return dict(model_sha256=digest, offsets=offsets, files=files)


def write_manifest(directory, digest, offsets):
    manifest = _manifest(directory, digest, offsets)
    with (directory / 'resident.json').open('x', encoding='ascii') as f:
        json.dump(manifest, f, sort_keys=True, indent=2)
        f.write('\n')


def verify_resident(directory, profile, digest):
    """Check consistency of trusted local build outputs. Hashes cannot establish provenance."""
    try:
        offsets = [int(value) for value in (profile / 'offsets.txt').read_text(encoding='ascii').split()]
        saved = json.loads((directory / 'resident.json').read_bytes())
        if saved != _manifest(directory, digest, offsets):
            raise ValueError('Files, weights or embedding offsets changed')
    except (OSError, ValueError) as error:
        raise RuntimeError(f'Invalid resident XDNA export: {error}') from error
