"""Machine-local settings for text indexing via the NPU model hub."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]


def model_dir():
    return Path(os.getenv('NPU_EMBEDDING_DIR', ROOT / 'bge-m3')).expanduser().resolve()


def settings(root=None):
    path = (root or model_dir()) / 'bulk-defaults.json'
    defaults = {'model': 'bge-m3:cls512', 'batch': 16, 'concurrency': 4}
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get('model') in ('bge-m3:cls512', 'bge-m3:cls1024'):
            return {**defaults, **saved}
    return defaults


def save_json(path, data):
    with NamedTemporaryFile('w', dir=path.parent, delete=False) as tmp:
        try:
            json.dump(data, tmp, ensure_ascii=False, indent=2, allow_nan=False)
            tmp.write('\n')
            tmp.flush()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
