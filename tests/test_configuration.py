import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from hub_runtime.app import build_app, main
from hub_runtime.configuration import load_config
from hub_runtime.rank_manager import RANK_MODEL, SYSTEMD_MODEL


def write_config(tmp_path, data):
    path = tmp_path / 'hub.json'
    path.write_text(json.dumps(data), encoding='utf-8')
    return path


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux launcher')
@pytest.mark.parametrize(
    ('options', 'expected'),
    [
        ({}, 'sdk'),
        ({'EMBEDDING_BACKEND': 'cpu'}, 'isolated'),
        ({'EMBEDDING_RUNTIME': 'isolated'}, 'isolated'),
    ],
)
def test_embeddings_launcher_selects_interpreter_before_loading_models(tmp_path, options, expected):
    env = {
        'PATH': os.environ['PATH'],
        'NPU_SERVICE': 'embeddings',
        'RYZEN_AI_INSTALLATION_PATH': str(tmp_path / 'sdk'),
        'EMBEDDING_VENV': str(tmp_path / 'isolated'),
        **options,
    }
    launcher = Path(__file__).resolve().parents[1] / 'run-npu-server'
    result = subprocess.run([launcher, '--check'], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 1
    assert str(tmp_path / expected / 'bin/python') in result.stderr


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux launcher')
@pytest.mark.parametrize('resident', [False, True])
def test_local_npu_launcher_uses_the_installed_profile(tmp_path, resident):
    root = tmp_path / 'local hub'
    (root / 'scripts').mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / 'scripts/run-local-npu.sh'
    launcher = shutil.copy(source, root / 'scripts')
    profile = root / 'build/next'
    if resident:
        (profile / 'resident').mkdir(parents=True)
    hub = root / 'run-model-hub'
    hub.write_text(
        '#!/bin/bash\n'
        'printf "%s\\n" "$PWD" "$@" "${RANKWEFT_XDNA_PROFILE-}" "${RANKWEFT_XDNA_RESIDENT-}"\n'
        'exit 42\n'
    )
    hub.chmod(0o755)
    env = {'PATH': os.environ['PATH'], 'RANKWEFT_XDNA_PROFILE': 'old', 'RANKWEFT_XDNA_RESIDENT': 'old'}
    result = subprocess.run([launcher], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 42, result.stderr
    expected = [str(profile), str(profile / 'resident')] if resident else ['', '']
    assert result.stdout.splitlines() == [str(root), '--config', 'config/local-npu.json', *expected]


def test_file_configures_remote_route_and_model_settings(tmp_path, monkeypatch):
    file = write_config(
        tmp_path,
        {
            'embeddings': {'model_dir': 'weights', 'batch_tokens': 4096},
            'remote_embeddings': {
                'url': 'http://192.168.1.50:8767',
                'token': 'secret',
                'wifi_ssid': 'Дом',
                'local_idle_seconds': 123,
            },
            'reranker': {'url': 'http://127.0.0.1:8765/v1/rerank'},
            'flm': {'idle_seconds': 360},
            'models': {RANK_MODEL: {'idle_seconds': 40}},
        },
    )
    monkeypatch.setenv('MODEL_HUB_REMOTE_EMBED_URL', 'http://bad.example')
    monkeypatch.setattr('hub_runtime.remote_embeddings.RemoteEmbeddings._monitor', lambda self: None)
    app = build_app(config=load_config(file))
    route = app.extensions['remote_embeddings']
    registry = app.extensions['model_registry']
    assert route.endpoint.host == '192.168.1.50'
    assert route.endpoint.headers == {'Authorization': 'Bearer secret'}
    assert route.ssid == 'Дом'
    assert route.local.root == tmp_path / 'weights'
    assert route.local.engine_settings['batch_tokens'] == 4096
    assert route.local.idle_seconds(route.profile) == 123
    assert registry.owner(SYSTEMD_MODEL).url == 'http://127.0.0.1:8765/v1/rerank'
    assert registry.owner(RANK_MODEL).idle_seconds(RANK_MODEL) == 40
    assert registry.owners['flm'].idle_seconds('minicpm-ocr:1.0') == 360
    route.close()


def test_explicit_null_disables_remote_even_with_legacy_environment(monkeypatch):
    monkeypatch.setenv('MODEL_HUB_REMOTE_EMBED_URL', 'http://192.168.1.50:8767')
    app = build_app(config={'remote_embeddings': {'url': None}})
    assert app.extensions['remote_embeddings'] is None


def test_config_reports_invalid_field_and_file(tmp_path):
    path = write_config(tmp_path, {'server': {'port': 65536}})
    with pytest.raises(ValueError, match=r'hub\.json: server\.port'):
        load_config(path)


def test_cuda_launch_from_file_uses_bind_settings_and_api_token(tmp_path, monkeypatch):
    path = write_config(
        tmp_path,
        {
            'server': {
                'host': '192.168.1.50',
                'port': 8770,
                'threads': 5,
                'api_token': 'test-token',
                'preload': [],
            },
            'embeddings': {'backend': 'cuda', 'batch_size': 8, 'cuda_tf32': 1},
        },
    )
    create = Mock()
    monkeypatch.setattr('hub_runtime.app.create_server', create)
    monkeypatch.setattr(sys, 'argv', ['model_hub.py', '--config', str(path)])
    main()
    (app,) = create.call_args.args
    assert create.call_args.kwargs == {
        'host': '192.168.1.50',
        'port': 8770,
        'threads': 5,
        'connection_limit': 128,
    }
    assert app.extensions['model_registry'].owners['embedding'].idle_seconds('bge-m3:cls1024') == 1800
    client = app.test_client()
    assert client.get('/v1/models').status_code == 401
    data = client.get('/v1/models', headers={'Authorization': 'Bearer test-token'}).json['data']
    assert data and all(item['backend'] == 'cuda' for item in data)
    create.return_value.run.assert_called_once()


def test_default_config_is_discovered_without_cli_or_environment(tmp_path, monkeypatch):
    file = write_config(tmp_path, {'server': {'port': 8769}})
    monkeypatch.setattr('hub_runtime.configuration.DEFAULT_CONFIG', file)
    assert load_config()['server']['port'] == 8769


@pytest.mark.parametrize('backend', ['npu', 'cuda'])
def test_launch_ignores_startup_warmup_even_for_old_systemd_command(tmp_path, monkeypatch, backend):
    path = write_config(
        tmp_path,
        {
            'server': {'preload': ['bge-m3:cls1024']},
            'embeddings': {'backend': backend},
        },
    )
    create = Mock()
    monkeypatch.setattr('hub_runtime.app.create_server', create)
    monkeypatch.setenv('MODEL_HUB_PRELOAD', 'bge-m3:cls1024')
    monkeypatch.setattr(
        sys, 'argv', ['model_hub.py', '--config', str(path), '--preload', 'bge-m3:cls1024', '--auto-preload']
    )
    main()
    (app,) = create.call_args.args
    assert all(not owner.status()['jobs'] for owner in app.extensions['model_registry'].owners.values())


def test_windows_template_is_cuda_and_defaults_to_half_hour_idle(tmp_path):
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / 'config' / 'model-hub.windows.example.json'
    file = tmp_path / 'model-hub.windows.json'
    file.write_bytes(source.read_bytes())
    config = load_config(file)
    app = build_app(config=config, embeddings_only=True)
    hub = app.extensions['model_registry'].owners['embedding']
    try:
        assert config['server']['host'] == '127.0.0.1'
        assert hub.root == tmp_path / 'bge-m3'
        assert hub.backend == config['embeddings']['backend'] == 'cuda'
        assert hub.idle_seconds('bge-m3:cls1024') == 1800
        assert hub.status()['jobs'] == []
    finally:
        hub.close()


def test_explicit_embedding_idle_overrides_backend_default():
    app = build_app(
        embeddings_only=True,
        config={
            'embeddings': {'idle_seconds': 120},
            'models': {'bge-m3:cls512': {'idle_seconds': 60}},
        },
    )
    hub = app.extensions['model_registry'].owners['embedding']
    try:
        assert hub.idle_seconds('bge-m3:cls1024') == 120
        assert hub.idle_seconds('bge-m3:cls512') == 60
    finally:
        hub.close()
