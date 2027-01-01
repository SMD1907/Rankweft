"""Build the public source archive from reviewed files without using the local Git history."""

import argparse
import gzip
import hashlib
import io
import re
import subprocess
import tarfile
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'scripts/release-files.txt'
SECRET = re.compile(
    r'-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----|\b(?:gh[pousr]_|github_pat_|hf_)[\w-]{20,}|\bAKIA[A-Z0-9]{16}\b'
)


def collect(root, *, tracked=False):
    names = (root / MANIFEST).read_text(encoding='utf-8').splitlines()
    if names != sorted(set(names)) or MANIFEST not in names:
        raise ValueError(f'Expected a sorted, unique {MANIFEST} including itself')
    if tracked:
        indexed = set(subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode().split('\0')[:-1])
        if diff := indexed.symmetric_difference(names):
            raise ValueError(f'Git differs from publication manifest: {sorted(diff)}')
    files = {}
    for name in names:
        path = root / name
        parts = PurePosixPath(name).parts
        if (
            not parts
            or PurePosixPath(name).is_absolute()
            or str(PurePosixPath(name)) != name
            or '\\' in name
            or ':' in name
            or '..' in parts
            or path.resolve() != path
            or not path.is_relative_to(root)
            or not path.is_file()
            or path.stat().st_size > 1024**2
            or path.name == 'AGENTS.md'
            or name in ('model-hub.json', 'model-hub.windows.json')
            or any(
                part.startswith(('.env', '.venv')) or part in ('model', 'bge-m3', '.git') for part in parts
            )
            or path.suffix.lower()
            in {'.pdf', '.pem', '.key', '.onnx', '.onnx_data', '.gguf', '.safetensors', '.rai', '.const'}
        ):
            raise ValueError(f'Invalid public path: {name}')
        data = path.read_bytes()
        if b'\x00' in data or SECRET.search(data.decode('utf-8')):
            raise ValueError(f'Binary file or possible secret: {name}')
        files[name] = data
    return files


def check_links(files):
    pages = {
        name: re.sub(r'^```.*?^```', '', data.decode(), flags=re.MULTILINE | re.DOTALL)
        for name, data in files.items()
        if name.endswith('.md')
    }
    anchors = {}
    for name, content in pages.items():
        headings = re.findall(r'^#{1,6} (.+)$', content, flags=re.MULTILINE)
        anchors[name] = {re.sub(r'[^\w -]', '', title.lower()).replace(' ', '-') for title in headings}
        anchors[name].update(re.findall(r'<a id="([^"]+)">', content))
    for name, content in pages.items():
        for link in re.findall(r'\]\(([^)\s]+)\)', content):
            target = urlsplit(link)
            if target.scheme or target.netloc:
                continue
            path = (ROOT / name).parent / unquote(target.path) if target.path else ROOT / name
            destination = path.resolve().relative_to(ROOT).as_posix()
            if destination not in files:
                raise ValueError(f'{name}: missing public link {link}')
            if (
                target.fragment
                and destination in pages
                and unquote(target.fragment) not in anchors[destination]
            ):
                raise ValueError(f'{name}: missing section {link}')


def archive(root, files):
    output = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=output, mode='wb', compresslevel=9, mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode='w') as bundle,
    ):
        for name, data in files.items():
            entry = tarfile.TarInfo('rankweft/' + name)
            entry.mode = 0o755 if (root / name).stat().st_mode & 0o111 else 0o644
            entry.size = len(data)
            bundle.addfile(entry, io.BytesIO(data))
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--tracked', action='store_true', help='Require an exact match to the public Git index'
    )
    args = parser.parse_args()
    files = collect(ROOT, tracked=args.tracked)
    check_links(files)
    data = archive(ROOT, files)
    target = ROOT / 'dist' / 'rankweft.tar.gz'
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(data)
    checksum = hashlib.sha256(data).hexdigest()
    target.with_suffix('.gz.sha256').write_text(f'{checksum}  {target.name}\n', encoding='ascii')
    print(f'{len(files)} files, {target.name}, SHA256 {checksum}')


if __name__ == '__main__':
    main()
