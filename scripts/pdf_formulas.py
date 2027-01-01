"""Serve a formula OCR model and export ragctl's PDF formula results as UTF-8 LaTeX."""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from hub_runtime.configuration import load_config
from hub_runtime.flm import flm_command
from hub_runtime.paddle import DEFAULT_PYTHON, PADDLE_MODEL, native_paddle_command, paddle_serve_args


@dataclass(frozen=True)
class Profile:
    model: str
    port: int
    mode: str
    jobs: int


PROFILES = {
    'qwen': Profile('qwen3vl-it:4b', 52628, 'context', 1),
    'minicpm': Profile('minicpm-ocr:1.0', 52625, 'image', 1),
    'paddle': Profile(PADDLE_MODEL, 52629, 'image', 8),
}
DEFAULT_PROFILE = 'paddle'
ROCM_PROBE = """
import torch

if not torch.version.hip or not torch.cuda.is_available():
    raise SystemExit('ROCm cannot see an AMD GPU inside the container')
result = torch.ones(8, device='cuda').sum().item()
if result != 8:
    raise SystemExit('ROCm GPU preflight returned an unexpected result')
print(f'ROCm {torch.version.hip}: {torch.cuda.get_device_name(0)} (GPU preflight passed)', flush=True)
""".strip()
FORMULA_HEADER = re.compile(r'^### Формула ([1-9]\d*) · стр\. ([1-9]\d*)[ \t]*$', re.MULTILINE)
CODE_FENCE = re.compile(r'\A```(?:latex|tex|math)?[ \t]*\n(.*?)\n```[ \t]*\Z', re.DOTALL | re.IGNORECASE)
DISPLAY_ENV = re.compile(
    r'\A\\begin\{((?:equation|align|alignat|flalign|gather|multline)\*?)\}.*\\end\{\1\}\Z',
    re.DOTALL,
)


def server_command(profile, port):
    if profile == PROFILES['paddle']:
        return ['vllm', *paddle_serve_args(profile.model, '127.0.0.1', port, 16384)]
    return flm_command(profile.model, port)


def rocm_paddle_command(port, *, image, max_seqs, max_model_len, gpu_memory_utilization, enforce_eager):
    args = paddle_serve_args(PROFILES['paddle'].model, '0.0.0.0', 8000, max(8192, max_model_len))
    args.extend(
        [
            '--dtype',
            'half',
            '--max-model-len',
            str(max_model_len),
            '--max-num-seqs',
            str(max_seqs),
            '--gpu-memory-utilization',
            str(gpu_memory_utilization),
            '--limit-mm-per-prompt',
            '{"image":1}',
        ]
    )
    if enforce_eager:
        args.append('--enforce-eager')
    return [
        'docker',
        'run',
        '--rm',
        '--init',
        '--device=/dev/kfd',
        '--device=/dev/dri',
        '--shm-size=1g',
        '--publish',
        f'127.0.0.1:{port}:8000',
        '--mount',
        'type=volume,source=ragctl-paddle-hf,target=/hf-cache',
        '--env',
        'HF_HOME=/hf-cache',
        '--entrypoint',
        '/bin/bash',
        image,
        '-c',
        'python -c "$1" || exit $?; shift; exec vllm "$@"',
        'paddle-rocm',
        ROCM_PROBE,
        *args,
    ]


def require_rocm_host():
    if not sys.platform.startswith('linux'):
        raise OSError('Paddle ROCm requires a Linux host')
    if not Path('/dev/kfd').exists() or not any(Path('/dev/dri').glob('renderD*')):
        raise OSError('ROCm devices are missing: /dev/kfd and /dev/dri/renderD* are required')
    if not shutil.which('docker'):
        raise OSError('Docker is required to start the Paddle ROCm backend')


def tex_formulas(markdown):
    if not markdown.strip():
        return '% Формулы не найдены.\n'
    headers = list(FORMULA_HEADER.finditer(markdown))
    if not headers or markdown[: headers[0].start()].strip():
        raise ValueError('Не удалось прочитать вывод ragctl ingest formulas')
    formulas = []
    for index, header in enumerate(headers, 1):
        number, page = map(int, header.groups())
        if number != index:
            raise ValueError('Нарушена нумерация формул в выводе ragctl')
        end = headers[index].start() if index < len(headers) else len(markdown)
        body = markdown[header.end() : end].strip()
        if fence := CODE_FENCE.fullmatch(body):
            body = fence[1].strip()
        for left, right in ((r'\[', r'\]'), ('$$', '$$'), (r'\(', r'\)'), ('$', '$')):
            if body.startswith(left) and body.endswith(right):
                body = body[len(left) : -len(right)].strip()
                break
        if not body:
            raise ValueError(f'Пустая формула {number}, страница {page}')
        if not DISPLAY_ENV.fullmatch(body):
            body = '\\[\n' + body + '\n\\]'
        formulas.append(f'% Формула {number}, страница {page}\n{body}\n')
    return '\n'.join(formulas)


def write_tex(path, tex):
    # Publish a complete result without replacing an existing file.
    handle = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False)
    try:
        with handle:
            handle.write(tex)
        os.link(handle.name, path)
    finally:
        Path(handle.name).unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    serve = commands.add_parser('serve', help='start a local vision inference server')
    extract = commands.add_parser('extract', help='recognize formulas in a PDF')
    for command in (serve, extract):
        command.add_argument('--profile', choices=PROFILES, default=DEFAULT_PROFILE)
        command.add_argument('--config', type=Path, help='Model Hub JSON config (default: model-hub.json)')
        command.add_argument('--port', type=int, help='override the local inference port')
    serve.add_argument(
        '--paddle-runtime',
        choices=('native', 'rocm'),
        default='native',
        help='Paddle vLLM runtime: local installation or AMD ROCm Docker image',
    )
    serve.add_argument('--rocm-image', help='Docker image with vLLM for your GPU (required for rocm)')
    serve.add_argument('--max-num-seqs', type=int, default=8, help='Paddle ROCm simultaneous sequences')
    serve.add_argument('--max-model-len', type=int, default=8192, help='Paddle ROCm context limit')
    serve.add_argument(
        '--gpu-memory-utilization', type=float, default=0.65, help='Paddle ROCm device memory fraction'
    )
    serve.add_argument('--enforce-eager', action='store_true', help='disable CUDA/HIP graphs for Paddle ROCm')
    extract.add_argument('pdf', type=Path)
    extract.add_argument('--pages', help='1-based page number or inclusive range, e.g. 3-5')
    extract.add_argument('--mode', choices=['image', 'context'], help='override the profile default')
    extract.add_argument('--jobs', type=int, help='override the profile’s HTTP concurrency')
    extract.add_argument(
        '--ragctl', default='ragctl', help='path to a ragctl executable with the ingest formulas command'
    )
    extract.add_argument('-o', '--output', type=Path, help='new UTF-8 .tex file (default: stdout)')
    args = parser.parse_args(argv)
    profile = PROFILES[args.profile]
    try:
        port = args.port if args.port is not None else profile.port
        if args.command == 'extract' and args.port is None:
            server = load_config(args.config).get('server', {})
            port = server['port'] if 'port' in server else int(os.getenv('MODEL_HUB_PORT', '8767'))
        if not 1 <= port <= 65535:
            parser.error('--port must be between 1 and 65535')
        if args.command == 'serve':
            if args.rocm_image is not None and args.paddle_runtime != 'rocm':
                parser.error('--rocm-image requires --paddle-runtime rocm')
            if args.paddle_runtime == 'rocm':
                if args.profile != 'paddle':
                    parser.error('--paddle-runtime rocm requires --profile paddle')
                if (
                    not args.rocm_image
                    or args.rocm_image.startswith('-')
                    or re.search(r'\s', args.rocm_image)
                ):
                    parser.error('--paddle-runtime rocm requires a Docker image name via --rocm-image')
                if not 1 <= args.max_num_seqs <= 32 or not 2048 <= args.max_model_len <= 131072:
                    parser.error('ROCm requires --max-num-seqs 1..32 and --max-model-len 2048..131072')
                if not 0 < args.gpu_memory_utilization <= 1:
                    parser.error('--gpu-memory-utilization must be in (0, 1]')
                require_rocm_host()
                command = rocm_paddle_command(
                    port,
                    image=args.rocm_image,
                    max_seqs=args.max_num_seqs,
                    max_model_len=args.max_model_len,
                    gpu_memory_utilization=args.gpu_memory_utilization,
                    enforce_eager=args.enforce_eager,
                )
            elif args.profile == 'paddle':
                settings = load_config(args.config).get('paddle', {})
                python = Path(settings.get('python', DEFAULT_PYTHON))
                if python.is_file() and os.access(python, os.X_OK):
                    command = native_paddle_command(profile.model, port, python=python, settings=settings)
                else:
                    command = server_command(profile, port)
            else:
                command = server_command(profile, port)
            os.execvp(command[0], command)
        if args.output is not None and os.path.lexists(args.output):
            raise FileExistsError(f'Файл уже существует: {args.output}')
        jobs = args.jobs if args.jobs is not None else profile.jobs
        mode = args.mode or profile.mode
        command = [
            args.ragctl,
            'ingest',
            'formulas',
            str(args.pdf.resolve()),
            '--model',
            profile.model,
            '--url',
            f'http://127.0.0.1:{port}/v1',
            '--mode',
            mode,
            '--jobs',
            str(jobs),
        ]
        if args.pages is not None:
            command.extend(['--pages', args.pages])
        result = subprocess.run(command, stdout=subprocess.PIPE, encoding='utf-8')
        if result.returncode:
            return result.returncode if result.returncode > 0 else 128 - result.returncode
        tex = tex_formulas(result.stdout)
        if args.output is None:
            sys.stdout.write(tex)
        else:
            write_tex(args.output, tex)
    except (OSError, ValueError) as error:
        print(f'[pdf-formulas] {error}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
