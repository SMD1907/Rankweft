import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.pdf_formulas import PROFILES, main, server_command

ROOT = Path(__file__).resolve().parents[1]
COMMAND = [sys.executable, '-m', 'scripts.pdf_formulas']


class PdfFormulasTest(unittest.TestCase):
    def test_extract_writes_utf8_latex_with_source_pages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ragctl = root / 'ragctl'
            argv_file = root / 'argv.json'
            markdown = (
                '### Формула 1 · стр. 3\n\n```latex\n$$K_{\\text{ср}}$$\n```\n\n'
                '### Формула 2 · стр. 5\n\n\\begin{align*}x &= y\\end{align*}\n'
            )
            ragctl.write_text(
                '#!/usr/bin/env python3\n'
                'import json, sys\n'
                'from pathlib import Path\n'
                f'Path({str(argv_file)!r}).write_text(json.dumps(sys.argv[1:]))\n'
                f'print({markdown!r})\n',
                encoding='utf-8',
            )
            ragctl.chmod(0o700)
            output = root / 'формулы.tex'
            command = [
                *COMMAND,
                'extract',
                str(root / 'sample.pdf'),
                '--ragctl',
                str(ragctl),
                '--profile',
                'qwen',
                '--port',
                '8767',
                '--pages',
                '3-5',
                '-o',
                str(output),
            ]
            subprocess.run(command, check=True, capture_output=True, cwd=ROOT)
            self.assertEqual(
                json.loads(argv_file.read_text()),
                [
                    'ingest',
                    'formulas',
                    str(root / 'sample.pdf'),
                    '--model',
                    'qwen3vl-it:4b',
                    '--url',
                    'http://127.0.0.1:8767/v1',
                    '--mode',
                    'context',
                    '--jobs',
                    '1',
                    '--pages',
                    '3-5',
                ],
            )
            expected = (
                '% Формула 1, страница 3\n\\[\nK_{\\text{ср}}\n\\]\n\n'
                '% Формула 2, страница 5\n\\begin{align*}x &= y\\end{align*}\n'
            )
            self.assertEqual(output.read_text(encoding='utf-8'), expected)
            result = subprocess.run(command, capture_output=True, cwd=ROOT)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(output.read_text(encoding='utf-8'), expected)

    def test_failed_ocr_does_not_publish_partial_tex(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ragctl = root / 'ragctl'
            ragctl.write_text(
                '#!/usr/bin/env python3\nprint("### Формула 1 · стр. 1\\n\\nx=1")\nraise SystemExit(2)\n',
                encoding='utf-8',
            )
            ragctl.chmod(0o700)
            output = root / 'formulas.tex'
            result = subprocess.run(
                [
                    *COMMAND,
                    'extract',
                    str(root / 'sample.pdf'),
                    '--ragctl',
                    str(ragctl),
                    '--port',
                    '8767',
                    '-o',
                    str(output),
                ],
                capture_output=True,
                cwd=ROOT,
            )
            self.assertEqual(result.returncode, 2)
            self.assertFalse(output.exists())

    def test_extract_uses_configured_hub_port_with_explicit_override(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / 'hub.json'
            config.write_text('{"server":{"port":8777}}', encoding='utf-8')
            argv = ['extract', 'sample.pdf', '--config', str(config), '--profile', 'minicpm']
            with patch('scripts.pdf_formulas.subprocess.run') as run:
                run.return_value = subprocess.CompletedProcess([], 0, stdout='')
                self.assertEqual(main(argv), 0)
                (command,) = run.call_args.args
                self.assertEqual(command[command.index('--url') + 1], 'http://127.0.0.1:8777/v1')
                self.assertEqual(main([*argv, '--port', '52625']), 0)
                (command,) = run.call_args.args
                self.assertEqual(command[command.index('--url') + 1], 'http://127.0.0.1:52625/v1')

    def test_rocm_paddle_launch_configures_gpu_probe_and_parallel_batch(self):
        with patch('scripts.pdf_formulas.require_rocm_host') as preflight:
            with patch('scripts.pdf_formulas.os.execvp', side_effect=OSError('fixture stop')) as launch:
                result = main(
                    [
                        'serve',
                        '--profile',
                        'paddle',
                        '--paddle-runtime',
                        'rocm',
                        '--rocm-image',
                        'example/rocm:tested',
                        '--port',
                        '52700',
                        '--max-num-seqs',
                        '4',
                        '--max-model-len',
                        '4096',
                        '--gpu-memory-utilization',
                        '.5',
                    ]
                )
        self.assertEqual(result, 2)
        preflight.assert_called_once_with()
        binary, command = launch.call_args.args
        self.assertEqual(binary, 'docker')
        self.assertEqual(command[command.index('--entrypoint') + 2], 'example/rocm:tested')
        self.assertIn('--device=/dev/kfd', command)
        self.assertIn('--device=/dev/dri', command)
        self.assertIn('127.0.0.1:52700:8000', command)
        probe = command[command.index('paddle-rocm') + 1]
        self.assertIn("device='cuda'", probe)
        self.assertIn('torch.version.hip', probe)
        self.assertEqual(command[command.index('--max-num-seqs') + 1], '4')
        self.assertEqual(command[command.index('--max-model-len') + 1], '4096')
        self.assertEqual(command[command.index('--gpu-memory-utilization') + 1], '0.5')

    def test_rocm_paddle_reports_unavailable_gpu_without_starting_docker(self):
        with patch('scripts.pdf_formulas.require_rocm_host', side_effect=OSError('missing device')):
            with patch('scripts.pdf_formulas.os.execvp') as launch:
                self.assertEqual(
                    main(['serve', '--paddle-runtime', 'rocm', '--rocm-image', 'example/rocm:tested']), 2
                )
        launch.assert_not_called()

    def test_paddle_requires_an_explicit_image_only_for_docker(self):
        for args in (
            ['--paddle-runtime', 'rocm'],
            ['--paddle-runtime', 'rocm', '--rocm-image=--privileged'],
            ['--rocm-image', 'example/rocm:tested'],
        ):
            with self.subTest(args=args), patch('scripts.pdf_formulas.os.execvp') as launch:
                with self.assertRaises(SystemExit) as error:
                    main(['serve', *args])
                self.assertEqual(error.exception.code, 2)
                launch.assert_not_called()

    def test_paddle_extraction_defaults_to_eight_http_requests(self):
        with (
            patch('scripts.pdf_formulas.load_config', return_value={'server': {'port': 8767}}),
            patch('scripts.pdf_formulas.subprocess.run') as run,
        ):
            run.return_value = subprocess.CompletedProcess([], 0, stdout='')
            self.assertEqual(main(['extract', 'sample.pdf']), 0)
        (command,) = run.call_args.args
        self.assertEqual(command[command.index('--model') + 1], 'PaddlePaddle/PaddleOCR-VL-1.6')
        self.assertEqual(command[command.index('--mode') + 1], 'image')
        self.assertEqual(command[command.index('--jobs') + 1], '8')
        self.assertEqual(command[command.index('--url') + 1], 'http://127.0.0.1:8767/v1')

    def test_standalone_defaults_to_native_paddle_environment(self):
        with (
            patch('scripts.pdf_formulas.load_config', return_value={'paddle': {'python': sys.executable}}),
            patch('scripts.pdf_formulas.os.execvp', side_effect=OSError('fixture stop')) as launch,
        ):
            self.assertEqual(main(['serve']), 2)
        binary, command = launch.call_args.args
        self.assertEqual(binary, sys.executable)
        self.assertEqual(command[2:4], ['serve', 'PaddlePaddle/PaddleOCR-VL-1.6'])
        self.assertEqual(command[command.index('--port') + 1], '52629')

    def test_inference_backends(self):
        self.assertEqual(server_command(PROFILES['qwen'], 52628)[:3], ['flm', 'serve', 'qwen3vl-it:4b'])
        self.assertEqual(server_command(PROFILES['minicpm'], 52625)[:3], ['flm', 'serve', 'minicpm-ocr:1.0'])
        self.assertEqual(
            server_command(PROFILES['paddle'], 52629)[:3], ['vllm', 'serve', 'PaddlePaddle/PaddleOCR-VL-1.6']
        )
