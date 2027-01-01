"""Download pinned models to staging and publish files without replacing existing ones."""

import argparse
import errno
import filecmp
import os
import signal
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from scripts import download_bge, prepare_long_profiles, prepare_reranker


@contextmanager
def model_lock(root):
    """Serialize downloads for a model directory across processes."""
    root.parent.mkdir(parents=True, exist_ok=True)
    lock = root.parent / f'.{root.name}.rankweft.lock'
    flags = os.O_CREAT | os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0)
    with os.fdopen(os.open(lock, flags, 0o600), 'r+b') as handle:
        if os.name == 'nt':
            import msvcrt

            if not os.fstat(handle.fileno()).st_size:
                handle.write(b'\0')
                handle.flush()
            while True:
                try:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    time.sleep(0.1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == 'nt':
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def source_files(family):
    if family == 'reranker':
        return [Path(name) for name in prepare_reranker.FILES]
    tokenizer = [Path(name) for name in download_bge.TOKENIZER_FILES]
    if family == 'standalone-npu':
        return tokenizer + [Path('bge-m3.onnx'), Path('bge-m3.onnx.data')]
    return tokenizer + [Path('onnx/model.onnx'), Path('onnx/model.onnx_data')]


def profile_files(family, lengths, dynamic):
    if family == 'reranker':
        return [Path('onnx/model_static128.onnx')]
    if family != 'embedding':
        return []
    if dynamic:
        return [Path('onnx/bge-m3-cls-dynamic.onnx')]
    return [Path(f'onnx/bge-m3-b1-s{length}.onnx') for length in lengths]


def prepare_profiles(root, family, lengths, dynamic):
    for target in profile_files(family, lengths, dynamic):
        path = root / target
        if path.is_file():
            continue
        if path.exists() or path.is_symlink() or not path.parent.resolve().is_relative_to(root):
            raise FileExistsError(f'Existing model path conflicts with profile: {path}')
        if family == 'reranker':
            prepare_reranker.prepare(root)
        else:
            length = None if dynamic else int(target.stem.rsplit('s', 1)[1])
            prepare_long_profiles.prepare(root, length)


def download_to(root, family):
    if family == 'reranker':
        prepare_reranker.download(root)
        for name in source_files(family):
            minimum = download_bge.MIN_WEIGHT_BYTES if name.name == 'model.onnx_data' else 1
            download_bge.require_file(root / name, 'reranker', minimum)
    else:
        graph = 'npu' if family == 'standalone-npu' else 'fp32'
        download_bge.main([graph, '--model-dir', str(root)])


def publish(stage, root, files):
    """Preflight every conflict, then create hard links without replacing files."""
    for relative in files:
        source, target = stage / relative, root / relative
        if not source.is_file() or source.is_symlink():
            raise RuntimeError(f'Incomplete model download: {source}')
        if not target.parent.resolve().is_relative_to(root):
            raise FileExistsError(f'Existing model directory points outside {root}: {target.parent}')
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise FileExistsError(f'Existing model path conflicts with download: {target}')
        if target.is_file() and not filecmp.cmp(source, target, shallow=False):
            raise FileExistsError(f'Existing model file conflicts with download: {target}')
    for relative in files:
        source, target = stage / relative, root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
        except FileExistsError:
            if target.is_symlink() or not target.is_file() or not filecmp.cmp(source, target, shallow=False):
                raise FileExistsError(f'Existing model file conflicts with download: {target}') from None


def fetch(root, family, *, lengths=(512, 1024), dynamic=False):
    """Ensure one pinned model and requested profiles; existing files are never replaced."""
    if family not in ('embedding', 'reranker', 'standalone-npu', 'standalone-cpu'):
        raise ValueError(f'Unknown model family: {family}')
    if any(length not in (512, 1024) for length in lengths):
        raise ValueError('Embedding length must be 512 or 1024')
    root = Path(root).expanduser().resolve()
    if root == root.parent:
        raise ValueError('The filesystem root cannot be used as a model directory')
    sources = source_files(family)
    profiles = profile_files(family, lengths, dynamic)
    with model_lock(root):
        if all((root / path).is_file() for path in sources):
            for relative in sources + profiles:
                path = root / relative
                if path.is_symlink() or not path.parent.resolve().is_relative_to(root):
                    raise FileExistsError(f'Existing model path conflicts with download: {path}')
                if path.exists():
                    download_bge.require_file(path, family)
            prepare_profiles(root, family, lengths, dynamic)
            return root
        with tempfile.TemporaryDirectory(prefix=f'.{root.name}.rankweft-', dir=root.parent) as temporary:
            stage = Path(temporary)
            download_to(stage, family)
            prepare_profiles(stage, family, lengths, dynamic)
            publish(stage, root, sources + profiles)
    return root


def main():
    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=('embedding', 'reranker', 'standalone-npu', 'standalone-cpu'))
    parser.add_argument('--model-dir', type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--length', type=int, choices=(512, 1024), action='append')
    group.add_argument('--dynamic', action='store_true')
    args = parser.parse_args()
    try:
        path = fetch(args.model_dir, args.family, lengths=args.length or (512, 1024), dynamic=args.dynamic)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f'[pull] {exc}\n[pull] Existing files were not replaced. Fix the error and retry.\n')
    print(f'[pull] Model ready: {path}', flush=True)


if __name__ == '__main__':
    main()
