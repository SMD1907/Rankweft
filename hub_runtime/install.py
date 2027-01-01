"""Install project dependencies into a managed, isolated Python environment."""

import os
import shutil
import subprocess
import sys
from contextlib import suppress
from pathlib import Path

from .bulk import ROOT

MARKERS = ('.rankweft-venv', '.ragctl-bge-m3-uv')


def interpreter(venv):
    return venv / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')


def isolated_path(env, override=None):
    default = ROOT / ('.venv-cuda' if sys.platform == 'win32' else '.venv')
    return Path((override and env.get(override)) or env.get('MODEL_HUB_VENV') or default).expanduser()


def sdk_path(env):
    return (
        Path(env.get('RYZEN_AI_INSTALLATION_PATH') or Path.home() / 'opt/ryzenai-venv').expanduser().resolve()
    )


def check_sdk_overlap(path, env):
    for sdk in {sdk_path(env), sdk_path({})}:
        if path.is_relative_to(sdk) or sdk.is_relative_to(path):
            raise ValueError(f'Path overlaps the AMD SDK: {path}')


def validate_environment(path):
    path = Path(path).expanduser()
    if path.is_symlink():
        raise ValueError(f'Refusing a linked environment: {path}')
    venv = path.resolve()
    check_sdk_overlap(venv, os.environ)
    if venv.exists():
        if not any((venv / name).is_file() and not (venv / name).is_symlink() for name in MARKERS):
            raise ValueError(f'Existing environment is not managed by Rankweft: {venv}')
        python = interpreter(venv)
        cfg = venv / 'pyvenv.cfg'
        if not cfg.is_file() or cfg.is_symlink() or python.parent.is_symlink() or not python.is_file():
            raise ValueError(f'Managed environment is incomplete or linked: {venv}. Choose a new --venv')
    return venv


def install(path=None, version=None):
    cuda = sys.platform == 'win32'
    venv = validate_environment(path or isolated_path(os.environ))
    uv = shutil.which('uv')
    if not uv:
        raise FileNotFoundError('uv not found. Install it from https://docs.astral.sh/uv/ and retry.')
    python = interpreter(venv)
    env = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(venv))
    command = [uv, 'sync', '--project', str(ROOT), '--locked', '--inexact']
    if not cuda:
        command.extend(('--group', 'cpu'))
    creating = not venv.exists()
    # Let uv check requires-python before creation. Never replace an existing interpreter.
    if not creating or version:
        command.extend(('--python', version if creating else str(python)))
    if creating:
        venv.mkdir(parents=True)
    try:
        subprocess.run(command, check=True, env=env)
    finally:
        # A failed download can leave a valid environment. Allow a retry in place.
        if creating and not venv.is_symlink() and (venv / 'pyvenv.cfg').is_file() and python.is_file():
            (venv / MARKERS[0]).touch(exist_ok=False)
        elif creating:
            with suppress(OSError):
                venv.rmdir()  # Only remove the empty directory we just reserved.
    if cuda:
        subprocess.run(
            [
                uv,
                'pip',
                'install',
                '--python',
                str(python),
                'onnxruntime-gpu[cuda,cudnn]>=1.21,<2',
                'onnx>=1.17,<2',
                'huggingface-hub>=0.34,<1',
                'sentencepiece',
            ],
            check=True,
            env=env,
        )
    subprocess.run([uv, 'pip', 'check', '--python', str(python)], check=True, env=env)
    provider = 'CUDAExecutionProvider' if cuda else 'CPUExecutionProvider'
    # Transformers provides tokenizers. ONNX Runtime handles inference without PyTorch.
    env.setdefault('TRANSFORMERS_NO_ADVISORY_WARNINGS', '1')
    check = (
        'import flask, huggingface_hub, onnx, onnxruntime, transformers, waitress\n'
        f'if "{provider}" not in onnxruntime.get_available_providers(): raise SystemExit("Missing {provider}")'
    )
    subprocess.run([str(python), '-c', check], check=True, env=env)
    print(f'[install] Environment ready: {venv}. No model weights were downloaded.', flush=True)
