"""Select an interpreter and environment for the public Rankweft launcher."""

import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

from .bulk import ROOT
from .configuration import load_config
from .install import check_sdk_overlap, interpreter, isolated_path, sdk_path
from .model_store import model_roots


def configuration(path, *, create=True):
    if path is not None:
        selected = Path(path).expanduser().resolve()
    elif sys.platform == 'win32':
        selected = ROOT / 'model-hub.windows.json'
        if not selected.exists():
            template = ROOT / 'config/model-hub.windows.example.json'
            if not create:
                return selected, load_config(template, base_dir=ROOT)
            try:
                with selected.open('xb') as output, template.open('rb') as source:
                    shutil.copyfileobj(source, output)
            except FileExistsError:
                pass
            else:
                print(f'[rankweft] Created {selected}', flush=True)
    else:
        selected = ROOT / 'config/local-npu.json'
    return selected, load_config(selected)


def executable(path, label):
    if not path.is_file() or (os.name != 'nt' and not os.access(path, os.X_OK)):
        raise FileNotFoundError(f'{label} Python missing: {path}')
    return path


def sdk_environment(venv, env):
    script = ROOT / 'scripts/ryzen-env.sh'
    command = [
        'bash',
        '-c',
        'set -eo pipefail; source "$1"; rankweft_ryzen_environment "$2"; env -0',
        'rankweft',
        str(script),
        str(venv),
    ]
    result = subprocess.run(command, env=env, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f'Cannot configure the AMD SDK: {os.fsdecode(result.stderr).strip()}')
    pairs = (entry.split(b'=', 1) for entry in result.stdout.split(b'\0') if entry)
    return {os.fsdecode(key): os.fsdecode(value) for key, value in pairs}


def common_environment():
    env = os.environ.copy()
    env.pop('RANKWEFT_FALLBACK_SITE', None)
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(ROOT), env.get('PYTHONPATH'))))
    env.setdefault('NPU_EMBEDDING_DIR', str(ROOT / 'bge-m3'))
    env.setdefault('TOKENIZERS_PARALLELISM', 'false')
    env.setdefault('RANKWEFT_AUTO_PULL', '1')
    return env


def fallback_site(env):
    venv = isolated_path(env).resolve()
    python = interpreter(venv)
    if not python.is_file():
        return None
    result = subprocess.run(
        [str(python), '-c', 'import sysconfig; print(sysconfig.get_path("purelib"))'],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f'Cannot inspect isolated environment: {python}')
    site = Path(result.stdout.strip()).resolve()
    if not site.is_dir() or not site.is_relative_to(venv):
        raise ValueError(f'Invalid isolated package directory: {site}')
    return str(site)


def selected_python(runtime, env, *, isolated_var=None):
    if runtime == 'sdk':
        venv = sdk_path(env)
        python = executable(interpreter(venv), 'AMD SDK')
        if site := fallback_site(env):
            env['RANKWEFT_FALLBACK_SITE'] = site
        env['MODEL_HUB_ORIGINAL_LD_LIBRARY_PATH'] = env.get('LD_LIBRARY_PATH', '')
        env = sdk_environment(venv, env)
    elif runtime in ('uv', 'isolated'):
        venv = isolated_path(env, isolated_var).resolve()
        check_sdk_overlap(venv, env)
        python = executable(interpreter(venv), 'Isolated environment')
    else:
        raise ValueError(f'Unknown runtime: {runtime} (expected sdk or uv)')
    return python, env


def exec_command(command, env):
    if os.name == 'nt':
        return subprocess.run(command, env=env, check=False).returncode
    os.execvpe(command[0], command, env)
    raise AssertionError('execvpe returned')


def check_providers(python, env):
    code = 'import sys, onnxruntime as ort; print(sys.executable); print(ort.get_available_providers())'
    return exec_command([str(python), '-c', code], env)


def serve(args):
    selected, config = configuration(args.config)
    model_roots(config)
    env = common_environment()
    if args.config is None and sys.platform != 'win32':
        env.pop('RANKWEFT_XDNA_PROFILE', None)
        env.pop('RANKWEFT_XDNA_RESIDENT', None)
        profile = ROOT / 'build/next'
        if (profile / 'resident').is_dir():
            env['RANKWEFT_XDNA_PROFILE'] = str(profile)
            env['RANKWEFT_XDNA_RESIDENT'] = str(profile / 'resident')
    runtime = config.get('server', {}).get('runtime') or env.get(
        'MODEL_HUB_RUNTIME', 'uv' if sys.platform == 'win32' else 'sdk'
    )
    if sys.platform == 'win32' and runtime == 'sdk':
        raise ValueError('The AMD SDK launcher is supported on Linux only')
    python, env = selected_python(runtime, env)
    if args.check:
        return check_providers(python, env)
    module = ['hub_runtime.bootstrap', 'hub_runtime.app'] if runtime == 'sdk' else ['hub_runtime.app']
    command = [str(python), '-u', '-m', *module, '--config', str(selected)]
    for flag in ('port', 'host', 'threads', 'embedding_backend'):
        value = getattr(args, flag)
        if value is not None:
            command.extend(('--' + flag.replace('_', '-'), str(value)))
    return exec_command(command, env)


def standalone(args):
    if sys.platform == 'win32':
        raise ValueError('The standalone NPU server is supported on Linux only')
    env = common_environment()
    model_roots(
        {
            'embeddings': {'model_dir': env['NPU_EMBEDDING_DIR']},
            'reranker': {'model_dir': env.get('NPU_MODEL_DIR', str(ROOT / 'model'))},
        }
    )
    mode = env.get('NPU_SERVICE', 'rerank')
    backend = env.get('EMBEDDING_BACKEND', '')
    runtime = env.get('EMBEDDING_RUNTIME', 'isolated' if mode == 'embeddings' and backend == 'cpu' else 'sdk')
    if mode not in ('rerank', 'embeddings', 'both'):
        raise ValueError(f'Invalid NPU_SERVICE: {mode}')
    if runtime not in ('sdk', 'isolated'):
        raise ValueError(f'Invalid EMBEDDING_RUNTIME: {runtime}')
    if mode == 'embeddings' and runtime == 'isolated':
        if backend == 'npu':
            raise ValueError('NPU requires EMBEDDING_RUNTIME=sdk')
        env['EMBEDDING_BACKEND'] = 'cpu' if backend in ('', 'auto') else backend
    else:
        runtime = 'sdk'
        env['EMBEDDING_BACKEND'] = backend or 'npu'
    python, env = selected_python(runtime, env, isolated_var='EMBEDDING_VENV')
    if runtime == 'isolated':
        env.setdefault('RANKWEFT_MODEL_PYTHON', str(python))
    env['NPU_SERVICE'] = mode
    env.setdefault('NPU_PORT', '8766' if mode == 'embeddings' else '8765')
    env.setdefault('NPU_MODEL_DIR', str(ROOT / 'model'))
    env.setdefault('PYTHONUNBUFFERED', '1')
    env.setdefault('PYTHONFAULTHANDLER', '1')
    if args.check:
        return check_providers(python, env)
    host, port = env.get('NPU_BIND', '127.0.0.1'), int(env['NPU_PORT'])
    try:
        with socket.create_server((host, port)):
            pass
    except OSError as exc:
        raise RuntimeError(f'Port {host}:{port} is unavailable: {exc}') from exc
    module = (
        ['hub_runtime.bootstrap', 'hub_runtime.standalone']
        if runtime == 'sdk'
        else ['hub_runtime.standalone']
    )
    command = [str(python), '-u', '-m', *module]
    return exec_command(command, env)


def benchmark(args):
    modules = {
        'quick-bge-512': 'benchmarks.quick_bge_pdf',
        'quick-bge-2056': 'benchmarks.quick_bge_2056',
        'bench-xdna': 'benchmarks.bench_xdna',
    }
    if not args or args[0] not in modules:
        raise ValueError('Unknown benchmark')
    env = common_environment()
    python, env = selected_python('sdk', env)
    if args[0] == 'quick-bge-512':
        env['MODEL_HUB_REQUIRE_CACHE'] = '1'
    return exec_command([str(python), '-u', '-m', 'hub_runtime.bootstrap', modules[args[0]], *args[1:]], env)
