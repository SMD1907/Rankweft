import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / 'rankweft'


def run_cli(tmp_path, *args, extra_env=None):
    env = {
        'PATH': os.environ['PATH'],
        'HOME': str(tmp_path),
        'RYZEN_AI_INSTALLATION_PATH': str(tmp_path / 'sdk'),
        **(extra_env or {}),
    }
    if sys.platform == 'win32':
        for name in ('SYSTEMROOT', 'WINDIR', 'PATHEXT', 'USERPROFILE'):
            if name in os.environ:
                env[name] = os.environ[name]
    return subprocess.run(
        [sys.executable, str(LAUNCHER), *map(str, args)],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_help_is_available_without_a_runtime(tmp_path):
    result = run_cli(tmp_path, '--help')
    assert result.returncode == 0, result.stderr
    assert all(name in result.stdout for name in ('install', 'pull', 'serve', 'standalone'))


def test_unknown_command_is_rejected(tmp_path):
    result = run_cli(tmp_path, 'not-a-command')
    assert result.returncode != 0
    assert 'not-a-command' in result.stderr


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux launchers')
def test_serve_check_reports_the_selected_missing_sdk(tmp_path):
    config = tmp_path / 'hub.json'
    config.write_text(json.dumps({'server': {'runtime': 'sdk'}}), encoding='utf-8')
    result = run_cli(tmp_path, 'serve', '--config', config, '--check')
    assert result.returncode != 0
    assert str(tmp_path / 'sdk' / 'bin' / 'python') in result.stderr


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux launchers')
def test_standalone_cpu_check_uses_the_isolated_environment(tmp_path):
    isolated = tmp_path / 'isolated environment'
    result = run_cli(
        tmp_path,
        'standalone',
        '--check',
        extra_env={
            'NPU_SERVICE': 'embeddings',
            'EMBEDDING_BACKEND': 'cpu',
            'EMBEDDING_VENV': str(isolated),
        },
    )
    assert result.returncode != 0
    assert str(isolated / 'bin' / 'python') in result.stderr


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux launchers')
def test_standalone_refuses_to_reuse_sdk_as_isolated_environment(tmp_path):
    sdk = tmp_path / 'sdk'
    result = run_cli(
        tmp_path,
        'standalone',
        '--check',
        extra_env={'NPU_SERVICE': 'embeddings', 'EMBEDDING_BACKEND': 'cpu', 'EMBEDDING_VENV': str(sdk)},
    )
    assert result.returncode != 0
    assert 'SDK' in result.stderr


def test_install_refuses_to_modify_the_sdk(tmp_path):
    sdk = tmp_path / 'sdk'
    sdk.mkdir()
    sentinel = sdk / 'keep'
    sentinel.write_text('original', encoding='utf-8')
    result = run_cli(tmp_path, 'install', '--venv', sdk)
    assert result.returncode != 0
    assert 'SDK' in result.stderr
    assert sentinel.read_text(encoding='utf-8') == 'original'


def test_install_refuses_an_unmanaged_environment(tmp_path):
    venv = tmp_path / 'my existing environment'
    venv.mkdir()
    sentinel = venv / 'keep'
    sentinel.write_text('original', encoding='utf-8')
    result = run_cli(tmp_path, 'install', '--venv', venv)
    assert result.returncode != 0
    assert 'environment' in result.stderr.lower()
    assert sentinel.read_text(encoding='utf-8') == 'original'


def test_install_rejects_overlapping_model_directories(tmp_path):
    model = tmp_path / 'shared models'
    config = tmp_path / 'hub.json'
    config.write_text(
        json.dumps(
            {'embeddings': {'model_dir': str(model)}, 'reranker': {'model_dir': str(model / 'ranker')}}
        ),
        encoding='utf-8',
    )
    result = run_cli(tmp_path, 'pull', 'bge-m3', '--config', config)
    assert result.returncode != 0
    assert 'overlap' in result.stderr.lower()
    assert not model.exists()


def test_pull_rejects_unknown_model_without_creating_directories(tmp_path):
    result = run_cli(tmp_path, 'pull', 'unknown-model')
    assert result.returncode != 0
    assert 'unknown' in result.stderr.lower()
    assert not (tmp_path / 'sdk').exists()


@pytest.mark.skipif(sys.platform != 'linux', reason='Executable Python fixture')
def test_pull_uses_configured_directory_and_selected_profile(tmp_path):
    work = tmp_path / 'with spaces'
    work.mkdir()
    config = work / 'hub.json'
    config.write_text(json.dumps({'embeddings': {'model_dir': 'weights'}}), encoding='utf-8')
    log = work / 'arguments.json'
    python = work / 'fake python'
    python.write_text(
        '#!/usr/bin/env python3\n'
        'import json, os, sys\n'
        'with open(os.environ["PULL_LOG"], "w") as file:\n'
        '    json.dump(sys.argv[1:], file)\n',
        encoding='utf-8',
    )
    python.chmod(0o755)
    result = run_cli(
        tmp_path,
        'pull',
        'bge-m3:cls512',
        '--config',
        config,
        extra_env={'RANKWEFT_MODEL_PYTHON': str(python), 'PULL_LOG': str(log)},
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(log.read_text()) == [
        '-u',
        '-m',
        'scripts.model_download',
        'embedding',
        '--model-dir',
        str(work / 'weights'),
        '--length',
        '512',
    ]


@pytest.mark.skipif(sys.platform != 'linux', reason='Executable uv fixture')
def test_install_is_repeatable_and_does_not_fetch_models(tmp_path):
    tools = tmp_path / 'tools'
    tools.mkdir()
    log = tmp_path / 'uv.log'
    uv = tools / 'uv'
    uv.write_text(
        '#!/usr/bin/env python3\n'
        'import json, os, pathlib, sys\n'
        'args = sys.argv[1:]\n'
        'with open(os.environ["UV_LOG"], "a") as file:\n'
        '    file.write(json.dumps(args) + "\\n")\n'
        'venv = pathlib.Path(os.environ["UV_PROJECT_ENVIRONMENT"])\n'
        'python = venv / "bin" / "python"\n'
        'if args[0] == "sync" and not python.exists():\n'
        '    (venv / "pyvenv.cfg").touch()\n'
        '    python.parent.mkdir(parents=True)\n'
        '    python.write_text("#!/bin/sh\\nexit 0\\n")\n'
        '    python.chmod(0o755)\n',
        encoding='utf-8',
    )
    uv.chmod(0o755)
    venv = tmp_path / 'isolated environment'
    model = tmp_path / 'weights'
    env = {
        'PATH': f'{tools}{os.pathsep}{os.environ["PATH"]}',
        'UV_LOG': str(log),
        'NPU_EMBEDDING_DIR': str(model),
    }
    for _ in range(2):
        result = run_cli(tmp_path, 'install', '--venv', venv, extra_env=env)
        assert result.returncode == 0, result.stderr
    commands = [json.loads(line) for line in log.read_text().splitlines()]
    first, second = [command for command in commands if command[0] == 'sync']
    assert '--python' not in first
    assert second == [*first, '--python', str(venv / 'bin/python')]
    assert (venv / '.rankweft-venv').is_file()
    assert not any(command[:2] == ['pip', 'install'] for command in commands)
    assert not model.exists()


def test_pull_invalid_flm_settings_are_reported_without_traceback(tmp_path):
    config = tmp_path / 'hub.json'
    config.write_text(json.dumps({'models': {'custom': None}}))
    result = run_cli(tmp_path, 'pull', 'custom', '--config', config)
    assert result.returncode == 1
    assert '[rankweft]' in result.stderr and 'custom' in result.stderr
    assert 'Traceback' not in result.stderr


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux launcher')
def test_cpu_launcher_uses_common_venv_when_no_override(tmp_path):
    isolated = tmp_path / 'custom'
    result = run_cli(
        tmp_path,
        'standalone',
        '--check',
        extra_env={'NPU_SERVICE': 'embeddings', 'EMBEDDING_BACKEND': 'cpu', 'MODEL_HUB_VENV': str(isolated)},
    )
    assert result.returncode == 1
    assert str(isolated / 'bin/python') in result.stderr


@pytest.mark.skipif(sys.platform != 'linux', reason='Local uv integration')
def test_incompatible_python_does_not_leave_an_unusable_environment(tmp_path):
    import shutil

    if not shutil.which('uv'):
        pytest.skip('uv unavailable')
    venv = tmp_path / 'new environment'
    result = run_cli(
        tmp_path,
        'install',
        '--venv',
        venv,
        '--python',
        '99.0',
        extra_env={'UV_OFFLINE': '1', 'UV_CACHE_DIR': str(tmp_path / 'cache')},
    )
    assert result.returncode == 1
    assert not venv.exists()
