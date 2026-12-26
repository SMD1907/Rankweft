"""Local FastFlowLM child process managed by the model hub."""

import os
import shutil

from .generation import GenerationHub, GenerationProcess
from .manager import ModelSpec

FLM_MODELS = ('qwen3vl-it:4b', 'minicpm-ocr:1.0')


def flm_command(model, port):
    return [
        'flm',
        'serve',
        model,
        '--host',
        '127.0.0.1',
        '--port',
        str(port),
        '--backend',
        'flm',
        '--pmode',
        'turbo',
        '--img-pre-resize',
        '4',
        '--cors',
        '0',
    ]


class FlmProcess(GenerationProcess):
    def __init__(self, spec):
        super().__init__(spec, flm_command, label='FLM', startup_timeout=spec.startup_timeout or 90)


class FlmHub(GenerationHub):
    def __init__(self, factory=FlmProcess, *, idle_seconds=None, idle_overrides=None, settings=None):
        if idle_seconds is None:
            idle_seconds = int(os.getenv('MODEL_HUB_FLM_IDLE_SECONDS', '300'))
        if idle_seconds <= 0:
            raise ValueError('MODEL_HUB_FLM_IDLE_SECONDS must be positive')
        super().__init__(factory=factory, idle_seconds=idle_seconds, idle_overrides=idle_overrides)
        self.settings = settings or {}

    def catalog(self):
        executable = shutil.which('flm')
        names = dict.fromkeys(FLM_MODELS)
        names.update(
            dict.fromkeys(name for name, options in self.settings.items() if options.get('engine') == 'flm')
        )
        return {
            name: ModelSpec(
                name,
                'npu',
                'flm',
                executable or 'flm',
                None,
                None,
                bool(executable),
                kind='generation',
                startup_timeout=self.settings.get(name, {}).get('startup_timeout', 90),
            )
            for name in names
        }
