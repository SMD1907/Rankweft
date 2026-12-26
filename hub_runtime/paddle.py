"""Model Hub adapter for PaddleOCR-VL on native vLLM ROCm."""

import os
import sys
from functools import partial
from pathlib import Path

from .generation import GenerationHub, GenerationProcess
from .manager import ModelSpec

PADDLE_MODEL = 'PaddlePaddle/PaddleOCR-VL-1.6'
DEFAULT_PYTHON = Path(__file__).resolve().parents[1] / '.venv-paddle-rocm' / 'bin' / 'python'


def paddle_serve_args(model, host, port, batch_tokens):
    return [
        'serve',
        model,
        '--host',
        host,
        '--port',
        str(port),
        '--trust-remote-code',
        '--max-num-batched-tokens',
        str(batch_tokens),
        '--no-enable-prefix-caching',
        '--mm-processor-cache-gb',
        '0',
    ]


def native_paddle_command(model, port, *, python, settings):
    max_model_len = settings.get('max_model_len', 8192)
    args = paddle_serve_args(model, '127.0.0.1', port, max(8192, max_model_len))
    args.extend(
        [
            '--dtype',
            'half',
            '--max-model-len',
            str(max_model_len),
            '--max-num-seqs',
            str(settings.get('max_num_seqs', 8)),
            '--gpu-memory-utilization',
            str(settings.get('gpu_memory_utilization', 0.65)),
            '--limit-mm-per-prompt',
            '{"image":1}',
        ]
    )
    if settings.get('enforce_eager', False):
        args.append('--enforce-eager')
    worker = Path(__file__).with_name('paddle_worker.py')
    return [str(python), str(worker), *args]


class PaddleHub(GenerationHub):
    paths = ('/v1/chat/completions',)

    def __init__(self, settings, model_settings=None, **kwargs):
        self.settings = settings
        self.model_settings = model_settings or {}
        self.python = Path(settings.get('python', DEFAULT_PYTHON))
        super().__init__(idle_seconds=settings.get('idle_seconds', 300), **kwargs)

    def catalog(self):
        available = (
            sys.platform.startswith('linux') and self.python.is_file() and os.access(self.python, os.X_OK)
        )
        timeout = self.model_settings.get('startup_timeout', self.settings.get('startup_timeout', 180))
        return {
            PADDLE_MODEL: ModelSpec(
                PADDLE_MODEL,
                'rocm',
                'vllm',
                str(self.python),
                None,
                None,
                available,
                kind='generation',
                startup_timeout=timeout,
            )
        }

    def _build(self, spec):
        if not Path('/dev/kfd').exists() or not any(Path('/dev/dri').glob('renderD*')):
            raise RuntimeError('Paddle ROCm requires /dev/kfd and /dev/dri/renderD* on the Hub host')
        command = partial(native_paddle_command, python=self.python, settings=self.settings)
        return GenerationProcess(
            spec, command, label='Paddle vLLM ROCm', startup_timeout=spec.startup_timeout, process_group=True
        )
