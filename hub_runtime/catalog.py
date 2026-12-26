"""Model registration and shared lifecycle settings."""

import json
import math
import os
from pathlib import Path


def load_settings():
    path = os.getenv('MODEL_HUB_CONFIG')
    if not path:
        return {}
    settings = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(settings, dict):
        raise ValueError('MODEL_HUB_CONFIG must map model names to settings objects')
    return validate_settings(settings)


def validate_settings(settings):
    for name, options in settings.items():
        if not isinstance(options, dict) or set(options) - {'engine', 'idle_seconds', 'startup_timeout'}:
            raise ValueError(f'{name}: expected engine, idle_seconds and/or startup_timeout')
        for key, value in options.items():
            if key == 'engine':
                if value != 'flm' or not name.strip():
                    raise ValueError(f'{name}: engine must be flm and requires a model name')
                continue
            if key == 'idle_seconds' and value is None:
                continue
            if type(value) not in (int, float) or not 0 < value <= 86400 or not math.isfinite(value):
                raise ValueError(f'{name}.{key}: expected a number in (0, 86400]')
    return settings


class Registry:
    def __init__(self):
        self.owners = {}
        self._by_model = {}

    def add(self, group, owner):
        models = owner.catalog()
        overlap = self._by_model.keys() & models.keys()
        if group in self.owners or overlap:
            raise ValueError(f'Duplicate model registration: {group}, {sorted(overlap)}')
        self.owners[group] = owner
        self._by_model.update(dict.fromkeys(models, owner))

    def catalog(self):
        return {name: spec for owner in self.owners.values() for name, spec in owner.catalog().items()}

    def owner(self, name):
        return self._by_model.get(name)

    def listed(self):
        return [model for owner in self.owners.values() for model in owner.listed()]

    def job(self, job_id):
        for owner in self.owners.values():
            if (job := owner.job(job_id)) is not None:
                return owner, job
        return None, None


def idle_settings(settings):
    return {name: options['idle_seconds'] for name, options in settings.items() if 'idle_seconds' in options}
