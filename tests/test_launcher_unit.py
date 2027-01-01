import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hub_runtime import cli, install, launch, model_store


@pytest.fixture
def clean_env(tmp_path, monkeypatch):
    for key in (
        'NPU_EMBEDDING_DIR',
        'NPU_MODEL_DIR',
        'MODEL_HUB_VENV',
        'RANKWEFT_MODEL_PYTHON',
        'MODEL_HUB_RUNTIME',
        'RANKWEFT_AUTO_PULL',
        'RANKWEFT_XDNA_PROFILE',
        'RANKWEFT_XDNA_RESIDENT',
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('RYZEN_AI_INSTALLATION_PATH', str(tmp_path / 'sdk'))


def test_cli_dispatches_commands(monkeypatch, tmp_path, clean_env):
    setup = Mock()
    pull = Mock()
    serve = Mock(return_value=0)
    solo = Mock(return_value=0)
    bench = Mock(return_value=0)
    monkeypatch.setattr(cli.install, 'install', setup)
    monkeypatch.setattr(cli, 'pull_model', pull)
    monkeypatch.setattr(cli.launch, 'serve', serve)
    monkeypatch.setattr(cli.launch, 'standalone', solo)
    monkeypatch.setattr(cli.launch, 'benchmark', bench)

    assert cli.main(['install', '--venv', str(tmp_path / 'env'), '--python', '3.13']) == 0
    setup.assert_called_once_with(tmp_path / 'env', '3.13')
    assert cli.main(['pull', 'bge-m3']) == 0
    assert pull.call_args.args[0].model == 'bge-m3'
    assert cli.main([]) == 0
    assert serve.call_args.args[0].config is None
    assert cli.main(['--port', '9999']) == 0
    assert serve.call_args.args[0].port == 9999
    assert cli.main(['standalone', '--check']) == 0
    assert solo.call_args.args[0].check
    assert cli.main(['_benchmark', 'bench-xdna']) == 0
    bench.assert_called_once_with(['bench-xdna'])
    setup.side_effect = ValueError('invalid environment')
    assert cli.main(['install']) == 1


@pytest.mark.parametrize(
    ('model', 'backend', 'family', 'lengths', 'dynamic'),
    [
        ('bge-m3', 'npu', 'embedding', (512, 1024), False),
        ('bge-m3:cls1024', 'npu', 'embedding', (1024,), False),
        ('bge-m3', 'cuda', 'embedding', (), True),
        ('bge-reranker', 'npu', 'reranker', (), False),
        ('bge-m3:standalone', 'npu', 'standalone-npu', (), False),
    ],
)
def test_pull_dispatches_model_and_backend(
    model, backend, family, lengths, dynamic, monkeypatch, tmp_path, clean_env
):
    config = {
        'embeddings': {'model_dir': str(tmp_path / 'embedding'), 'backend': backend},
        'reranker': {'model_dir': str(tmp_path / 'ranker')},
    }
    monkeypatch.setattr(cli.launch, 'configuration', lambda *args, **kwargs: (None, config))
    download = Mock()
    monkeypatch.setattr(cli, 'run_download', download)
    cli.pull_model(SimpleNamespace(model=model, config=None, model_dir=None))
    expected = tmp_path / ('ranker' if family == 'reranker' else 'embedding')
    download.assert_called_once_with(expected, family, lengths=lengths, dynamic=dynamic)


def test_pull_flm_and_unknown_model(monkeypatch, clean_env):
    monkeypatch.setattr(cli.launch, 'configuration', lambda *args, **kwargs: (None, {}))
    monkeypatch.setattr(cli.shutil, 'which', lambda name: '/fake/flm')
    pull = Mock()
    monkeypatch.setattr(cli, 'run_flm_pull', pull)
    cli.pull_model(SimpleNamespace(model='qwen3vl-it:4b', config=None, model_dir=None))
    pull.assert_called_once_with('/fake/flm', 'qwen3vl-it:4b')
    with pytest.raises(ValueError, match='Unknown model'):
        cli.pull_model(SimpleNamespace(model='unknown', config=None, model_dir=None))
    with pytest.raises(ValueError, match='FLM manages'):
        cli.pull_model(SimpleNamespace(model='qwen3vl-it:4b', config=None, model_dir=Path('other')))


@pytest.mark.skipif(sys.platform == 'win32', reason='Linux isolated environment')
def test_installer_reuses_managed_venv_without_touching_sdk(tmp_path, monkeypatch, clean_env):
    calls = []
    monkeypatch.setattr(install.shutil, 'which', lambda name: '/fake/uv')

    def run(command, **kwargs):
        calls.append(command)
        if command[1] == 'sync' and '--python' not in command:
            target = Path(kwargs['env']['UV_PROJECT_ENVIRONMENT'])
            (target / 'pyvenv.cfg').touch()
            python = target / 'bin/python'
            python.parent.mkdir(parents=True)
            python.touch()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(install.subprocess, 'run', run)
    venv = tmp_path / 'environment'
    install.install(venv)
    install.install(venv)
    assert (venv / '.rankweft-venv').is_file()
    first, second = [command for command in calls if command[1] == 'sync']
    assert '--python' not in first and '--locked' in first
    assert second == [*first, '--python', str(venv / 'bin/python')]
    assert not any(command[:3] == ['/fake/uv', 'pip', 'install'] for command in calls)


@pytest.mark.skipif(sys.platform == 'win32', reason='Symlink permissions')
def test_installer_rejects_linked_environment_before_running_uv(tmp_path, monkeypatch, clean_env):
    sdk = tmp_path / 'sdk'
    sdk.mkdir()
    venv = tmp_path / 'environment'
    venv.symlink_to(sdk, target_is_directory=True)
    monkeypatch.setattr(install.shutil, 'which', lambda name: '/fake/uv')
    run = Mock()
    monkeypatch.setattr(install.subprocess, 'run', run)
    with pytest.raises(ValueError, match='linked environment'):
        install.install(venv)
    run.assert_not_called()


def test_sdk_bootstrap_prefers_existing_sdk_packages(tmp_path, monkeypatch):
    import importlib.machinery

    from hub_runtime import bootstrap

    sdk = tmp_path / 'sdk'
    fallback = tmp_path / 'fallback'
    sdk.mkdir()
    fallback.mkdir()
    (sdk / 'onnxruntime.py').write_text('provider = "sdk"')
    (fallback / 'onnxruntime.py').write_text('provider = "cpu"')
    (fallback / 'flask.py').write_text('')
    monkeypatch.setattr(sys, 'path', [str(sdk)])
    monkeypatch.setenv('RANKWEFT_FALLBACK_SITE', str(fallback))
    monkeypatch.setattr(sys, 'argv', ['bootstrap', 'hub_runtime.app', '--port', '8877'])
    run = Mock()
    monkeypatch.setattr(bootstrap.runpy, 'run_module', run)
    bootstrap.main()
    assert importlib.machinery.PathFinder.find_spec('onnxruntime').origin == str(sdk / 'onnxruntime.py')
    assert importlib.machinery.PathFinder.find_spec('flask').origin == str(fallback / 'flask.py')
    assert sys.argv == ['bootstrap', '--port', '8877']
    run.assert_called_once_with('hub_runtime.app', run_name='__main__', alter_sys=True)


def test_installer_rejects_unmanaged_and_sdk_paths(tmp_path, clean_env):
    sdk = tmp_path / 'sdk'
    sdk.mkdir()
    with pytest.raises(ValueError, match='SDK'):
        install.validate_environment(sdk / 'subdirectory')
    unknown = tmp_path / 'unknown'
    unknown.mkdir()
    with pytest.raises(ValueError, match='not managed'):
        install.validate_environment(unknown)


@pytest.mark.skipif(sys.platform == 'win32', reason='Linux interpreter layout')
def test_selected_python_keeps_venv_interpreter_symlink(tmp_path, monkeypatch, clean_env):
    venv = tmp_path / 'environment'
    python = venv / 'bin/python'
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    monkeypatch.setenv('MODEL_HUB_VENV', str(venv))
    selected, _ = launch.selected_python('uv', launch.common_environment())
    assert selected == python


@pytest.mark.skipif(sys.platform == 'win32', reason='Linux interpreter layout')
def test_serve_uses_explicit_config_and_isolated_python(tmp_path, monkeypatch, clean_env):
    venv = tmp_path / 'environment'
    python = venv / 'bin/python'
    python.parent.mkdir(parents=True)
    python.touch()
    python.chmod(0o755)
    monkeypatch.setenv('MODEL_HUB_VENV', str(venv))
    config = tmp_path / 'server.json'
    config.write_text(json.dumps({'server': {'runtime': 'uv'}, 'embeddings': {'model_dir': 'weights'}}))
    monkeypatch.setattr(launch, 'exec_command', lambda command, env: (command, env))
    args = SimpleNamespace(
        config=config, check=False, host=None, port=9876, threads=3, embedding_backend=None
    )
    command, env = launch.serve(args)
    assert command == [
        str(python),
        '-u',
        '-m',
        'hub_runtime.app',
        '--config',
        str(config),
        '--port',
        '9876',
        '--threads',
        '3',
    ]
    assert env['RANKWEFT_AUTO_PULL'] == '1'
    args.check = True
    command, _ = launch.serve(args)
    assert command[:2] == [str(python), '-c']
    assert 'get_available_providers' in command[2]


@pytest.mark.skipif(sys.platform == 'win32', reason='Linux standalone')
def test_standalone_uses_isolated_environment_for_model_preparation(tmp_path, monkeypatch, clean_env):
    python = tmp_path / 'isolated/bin/python'
    python.parent.mkdir(parents=True)
    python.touch()
    python.chmod(0o755)
    monkeypatch.setenv('NPU_SERVICE', 'embeddings')
    monkeypatch.setenv('EMBEDDING_BACKEND', 'cpu')
    monkeypatch.setenv('EMBEDDING_VENV', str(python.parent.parent))
    monkeypatch.setattr(launch, 'exec_command', lambda command, env: (command, env))
    command, env = launch.standalone(SimpleNamespace(check=True))
    assert command[0] == str(python)
    assert env['RANKWEFT_MODEL_PYTHON'] == str(python)
    assert env['NPU_PORT'] == '8766'
    monkeypatch.setenv('NPU_SERVICE', 'invalid')
    with pytest.raises(ValueError, match='Invalid NPU_SERVICE'):
        launch.standalone(SimpleNamespace(check=True))


def test_download_command_and_child_environment(tmp_path, monkeypatch, clean_env):
    monkeypatch.setenv('RANKWEFT_MODEL_PYTHON', sys.executable)
    monkeypatch.setenv('LD_LIBRARY_PATH', '/amd')
    monkeypatch.setenv('MODEL_HUB_ORIGINAL_LD_LIBRARY_PATH', '/original')
    monkeypatch.setenv('MODEL_HUB_ADMIN_TOKEN', 'private')
    monkeypatch.setenv('MODEL_ADMIN_TOKEN', 'private')
    env = model_store.child_environment()
    assert 'MODEL_ADMIN_TOKEN' not in env
    assert env['LD_LIBRARY_PATH'] == '/original'
    assert 'MODEL_HUB_ADMIN_TOKEN' not in env
    run = Mock()
    monkeypatch.setattr(model_store, 'run_child', run)
    root = tmp_path / 'weights'
    model_store.run_download(root, 'embedding', lengths=(512,))
    command = run.call_args.args[0]
    assert command[-4:] == ['--model-dir', str(root), '--length', '512']
    model_store.run_download(root, 'embedding', dynamic=True)
    assert run.call_args.args[0][-1] == '--dynamic'
    model_store.run_flm_pull('/fake/flm', 'qwen3vl-it:4b')
    assert run.call_args.args[0] == ['/fake/flm', 'pull', 'qwen3vl-it:4b']


def test_child_failure_and_shutdown_are_reported(monkeypatch):
    process = Mock()
    process.wait.return_value = 2
    process.poll.return_value = None
    monkeypatch.setattr(model_store.subprocess, 'Popen', lambda *args, **kwargs: process)
    with pytest.raises(RuntimeError, match='exit 2'):
        model_store.run_child(['fake'])
    process.wait.return_value = 0
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(RuntimeError, match='cancelled'):
        model_store.run_child(['fake'], cancelled=cancelled)
    process.terminate.assert_called_once()


def test_model_roots_and_standalone_preparation(tmp_path, monkeypatch, clean_env):
    embedding, ranker = model_store.model_roots(
        {
            'embeddings': {'model_dir': str(tmp_path / 'emb')},
            'reranker': {'model_dir': str(tmp_path / 'rank')},
        }
    )
    with pytest.raises(ValueError, match='overlap'):
        model_store.model_roots(
            {'embeddings': {'model_dir': str(embedding)}, 'reranker': {'model_dir': str(embedding / 'rank')}}
        )
    with pytest.raises(ValueError, match='SDK'):
        model_store.model_roots({'embeddings': {'model_dir': str(tmp_path / 'sdk/models')}})
    download = Mock()
    monkeypatch.setattr(model_store, 'run_download', download)
    monkeypatch.delenv('EMBEDDING_NPU_GRAPH', raising=False)
    cancelled = threading.Event()
    model_store.prepare_standalone_embedding(embedding, 'npu', cancelled)
    assert os.environ['EMBEDDING_NPU_GRAPH'] == str(embedding / 'onnx/bge-m3-b1-s1024.onnx')
    download.assert_called_once_with(embedding, 'embedding', lengths=(1024,), cancelled=cancelled)
    monkeypatch.setenv('EMBEDDING_NPU_GRAPH', str(tmp_path / 'missing.onnx'))
    with pytest.raises(FileNotFoundError, match='Configured NPU graph'):
        model_store.prepare_standalone_embedding(embedding, 'npu', cancelled)
    download.reset_mock()
    model_store.prepare_standalone_embedding(embedding, 'cpu', cancelled)
    download.assert_called_once_with(embedding, 'standalone-cpu', cancelled=cancelled)
    download.reset_mock()
    model_store.prepare_standalone_reranker(ranker, cancelled)
    download.assert_called_once_with(ranker, 'reranker', cancelled=cancelled)


@pytest.mark.skipif(sys.platform == 'win32', reason='Linux interpreter symlink')
def test_model_preparation_keeps_venv_interpreter_symlink(tmp_path, monkeypatch, clean_env):
    python = tmp_path / 'isolated environment/bin/python'
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    monkeypatch.setenv('RANKWEFT_MODEL_PYTHON', str(python))
    run = Mock()
    monkeypatch.setattr(model_store, 'run_child', run)
    model_store.run_download(tmp_path / 'weights', 'standalone-cpu')
    assert run.call_args.args[0][0] == str(python)


def test_windows_installer_selects_cuda_only(tmp_path, monkeypatch, clean_env):
    monkeypatch.setattr(sys, 'platform', 'win32')
    monkeypatch.setattr(install.shutil, 'which', lambda name: 'uv')
    env = tmp_path / 'gpu'
    python = env / 'Scripts/python.exe'
    python.parent.mkdir(parents=True)
    python.touch()
    (env / 'pyvenv.cfg').touch()
    (env / '.rankweft-venv').touch()
    run = Mock()
    monkeypatch.setattr(install.subprocess, 'run', run)
    install.install(env)
    commands = [call.args[0] for call in run.call_args_list]
    assert all('cpu' not in command for command in commands)
    # The CUDA add-ons must not override the Hugging Face stack resolved by uv sync.
    extras = next(command for command in commands if command[1:3] == ['pip', 'install'])
    assert not any(arg.startswith(('huggingface-hub', 'transformers', 'tokenizers')) for arg in extras)
    cuda = next(arg for command in commands for arg in command if arg.startswith('onnxruntime-gpu'))
    assert 'cuda,cudnn' in cuda and '>=' in cuda and '==' not in cuda
    assert any('CUDAExecutionProvider' in command[-1] for command in commands)


def test_installer_rejects_broken_environment_before_sync(tmp_path, clean_env, monkeypatch):
    folder = tmp_path / 'old'
    python = install.interpreter(folder)
    python.parent.mkdir(parents=True)
    python.touch()
    (folder / '.rankweft-venv').touch()
    run = Mock()
    monkeypatch.setattr(install.subprocess, 'run', run)
    monkeypatch.setattr(install.shutil, 'which', lambda name: 'uv')
    with pytest.raises(ValueError, match='incomplete'):
        install.install(folder)
    run.assert_not_called()


def test_failed_sync_can_resume_in_same_environment(tmp_path, clean_env, monkeypatch):
    import subprocess

    folder = tmp_path / 'interrupted'
    python = install.interpreter(folder)
    monkeypatch.setenv('MODEL_HUB_VENV', str(folder))
    monkeypatch.setattr(install.shutil, 'which', lambda name: 'uv')

    def interrupt(command, **kwargs):
        assert kwargs['env']['UV_PROJECT_ENVIRONMENT'] == str(folder)
        python.parent.mkdir(parents=True)
        python.touch()
        (folder / 'pyvenv.cfg').touch()
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(install.subprocess, 'run', interrupt)
    with pytest.raises(subprocess.CalledProcessError):
        install.install()
    assert (folder / '.rankweft-venv').is_file()
    run = Mock()
    monkeypatch.setattr(install.subprocess, 'run', run)
    install.install()
    assert run.call_args_list[0].args[0][-2:] == ['--python', str(python)]
