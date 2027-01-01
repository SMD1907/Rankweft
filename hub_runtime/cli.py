"""The single public command for installation, models and servers."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from . import install, launch
from .catalog import validate_settings
from .flm import FLM_MODELS
from .model_store import model_roots, run_download, run_flm_pull


def parser():
    result = argparse.ArgumentParser(prog='rankweft', description=__doc__)
    commands = result.add_subparsers(dest='command')
    setup = commands.add_parser('install', help='Install dependencies without downloading models')
    setup.add_argument('--venv', type=Path, help='New or previously managed environment')
    setup.add_argument(
        '--python', help='Python for a new environment (default: uv selects a compatible version)'
    )
    pull = commands.add_parser('pull', help='Download and prepare one model')
    pull.add_argument(
        'model',
        help='bge-m3, bge-m3:cls512, bge-m3:cls1024, bge-m3:cpu, bge-m3:standalone, bge-reranker or an FLM model',
    )
    pull.add_argument('--config', type=Path, help='Hub JSON configuration')
    pull.add_argument('--model-dir', type=Path, help='Model directory (BGE only)')
    server = commands.add_parser('serve', help='Run the Hub (default)')
    server.add_argument('--config', type=Path, help='Hub JSON configuration')
    server.add_argument('--check', action='store_true', help='Show the interpreter and ONNX providers')
    server.add_argument('--host')
    server.add_argument('--port', type=int)
    server.add_argument('--threads', type=int)
    server.add_argument('--embedding-backend', choices=('npu', 'cuda'))
    solo = commands.add_parser('standalone', help='Run the standalone BGE server on Linux')
    solo.add_argument('--check', action='store_true', help='Show the interpreter and ONNX providers')
    return result


def pull_model(args):
    _, config = launch.configuration(args.config, create=False)
    aliases = {
        'bge-m3': ('embedding', (512, 1024)),
        'BAAI/bge-m3': ('embedding', (512, 1024)),
        'bge-m3:cls512': ('embedding', (512,)),
        'bge-m3:cls1024': ('embedding', (1024,)),
        'bge-m3:standalone': ('standalone-npu', ()),
        'bge-m3:cpu': ('standalone-cpu', ()),
        'bge-reranker': ('reranker', ()),
        'BAAI/bge-reranker-v2-m3': ('reranker', ()),
    }
    if args.model not in aliases:
        custom_flm = validate_settings(config.get('models', {})).get(args.model, {}).get('engine') == 'flm'
        if args.model not in FLM_MODELS and not custom_flm:
            raise ValueError(f'Unknown model: {args.model}')
        if args.model_dir:
            raise ValueError('FLM manages its own model directory')
        executable = shutil.which('flm')
        if not executable:
            raise FileNotFoundError('flm not found. Install FastFlowLM before pulling this model.')
        run_flm_pull(executable, args.model)
        return
    family, lengths = aliases[args.model]
    section = 'reranker' if family == 'reranker' else 'embeddings'
    if args.model_dir:
        config.setdefault(section, {})['model_dir'] = str(args.model_dir.expanduser().resolve())
    embedding, reranker = model_roots(config)
    root = reranker if family == 'reranker' else embedding
    dynamic = family == 'embedding' and config.get('embeddings', {}).get('backend') == 'cuda'
    if dynamic and config.get('embeddings', {}).get('cuda_precision', 'fp32') == 'fp16':
        raise ValueError('FP16 requires a separately verified export; see docs/windows-cuda.md')
    run_download(root, family, lengths=() if dynamic else lengths, dynamic=dynamic)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith('-') and argv[0] not in ('-h', '--help'):
        argv.insert(0, 'serve')
    try:
        if argv[0] == '_benchmark':
            return launch.benchmark(argv[1:])
        args = parser().parse_args(argv)
        if args.command == 'install':
            install.install(args.venv, args.python)
        elif args.command == 'pull':
            pull_model(args)
        elif args.command == 'serve':
            return launch.serve(args)
        elif args.command == 'standalone':
            return launch.standalone(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'[rankweft] {exc}', file=sys.stderr)
        return 1
    return 0
