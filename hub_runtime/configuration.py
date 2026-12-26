"""Read the Model Hub JSON configuration without importing model dependencies."""

import argparse
import json
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'model-hub.json'

EMBEDDING_LIMITS = {
    'batch_size': (1, 256),
    'batch_tokens': (128, 131072),
    'batch_wait_ms': (0, 100),
    'ram_cache': (0, 65536),
    'max_pending': (1, 65536),
    'cuda_tf32': (0, 1),
}


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def integer(low, high):
    return lambda value: type(value) is int and low <= value <= high


def seconds(high):
    return lambda value: type(value) in (int, float) and 0 < value <= high


def optional(check):
    return lambda value: value is None or check(value)


SECTIONS = {
    'server': {
        'runtime': lambda value: value in ('sdk', 'uv'),
        'host': nonempty,
        'port': integer(1, 65535),
        'threads': integer(1, 64),
        'max_http_bytes': integer(1, 2**31 - 1),
        'preload': lambda value: isinstance(value, list) and all(nonempty(item) for item in value),
        'api_token': optional(nonempty),
        'admin_token': optional(nonempty),
    },
    'embeddings': {
        'backend': lambda value: value in ('npu', 'cuda'),
        'cuda_precision': lambda value: value in ('fp32', 'fp16'),
        'model_dir': nonempty,
        'cache_dir': nonempty,
        'idle_seconds': optional(seconds(86400)),
        **{key: integer(*limits) for key, limits in EMBEDDING_LIMITS.items()},
    },
    'remote_embeddings': {
        'url': optional(nonempty),
        'token': optional(nonempty),
        'wifi_ssid': optional(nonempty),
        'profile': nonempty,
        'probe_seconds': seconds(3600),
        'health_timeout': seconds(10),
        'request_timeout': seconds(600),
        'local_idle_seconds': optional(seconds(86400)),
    },
    'reranker': {'url': optional(nonempty), 'model_dir': nonempty},
    'flm': {'idle_seconds': seconds(86400)},
    'paddle': {
        'enabled': lambda value: type(value) is bool,
        'python': nonempty,
        'idle_seconds': optional(seconds(86400)),
        'startup_timeout': seconds(86400),
        'max_num_seqs': integer(1, 32),
        'max_model_len': integer(2048, 131072),
        'gpu_memory_utilization': seconds(1),
        'enforce_eager': lambda value: type(value) is bool,
    },
    'models': {},
}


def load_config(path=None):
    if path is None and not DEFAULT_CONFIG.exists():
        return {}
    path = Path(path or DEFAULT_CONFIG).expanduser().resolve()
    try:
        config = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(config, dict):
            raise ValueError('expected a JSON object')
        for section, values in config.items():
            if section not in SECTIONS or not isinstance(values, dict):
                raise ValueError(f'{section}: expected a supported settings section')
            if section == 'models':
                continue
            for key, value in values.items():
                check = SECTIONS[section].get(key)
                if check is None or not check(value):
                    raise ValueError(f'{section}.{key}: unknown field or invalid value')
                if key in ('model_dir', 'cache_dir', 'python'):
                    values[key] = str(path.parent / Path(value).expanduser())
        return config
    except (OSError, ValueError) as exc:
        raise ValueError(f'{path}: {exc}') from exc


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config', type=Path)
    args, _ = parser.parse_known_args()
    try:
        print(load_config(args.config).get('server', {}).get('runtime', ''))
    except ValueError as exc:
        parser.error(str(exc))
