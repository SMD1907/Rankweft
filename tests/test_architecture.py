"""Ensure the application core remains usable outside a Flask request."""

import ast
import json
import re
from pathlib import Path

import pytest

from hub_runtime.app import build_app
from hub_runtime.configuration import load_config
from hub_runtime.runtime import create_hub

ROOT = Path(__file__).resolve().parents[1]


def test_api_reference_covers_all_routes():
    app = build_app(config={'remote_embeddings': {'url': None}, 'reranker': {'url': None}})
    try:
        reference = (ROOT / 'docs/api.md').read_text(encoding='utf-8')
        for rule in app.url_map.iter_rules():
            if rule.endpoint != 'static':
                assert rule.rule.replace('<job_id>', '{id}') in reference
    finally:
        app.extensions['hub'].close()


def test_documentation_examples_are_valid():
    for path in [*ROOT.glob('*.md'), *(ROOT / 'docs').glob('*.md')]:
        contents = path.read_text(encoding='utf-8')
        for language, example in re.findall(r'^```(json|python)\n(.*?)^```', contents, re.M | re.S):
            if language == 'python':
                compile(example, str(path), 'exec')
            else:
                try:
                    json.loads(example)
                except json.JSONDecodeError as error:
                    pytest.fail(f'{path}: {error}')


def test_model_modules_do_not_depend_on_http_handlers():
    for path in (ROOT / 'hub_runtime').glob('*.py'):
        if path.name in {'app.py', 'standalone.py', 'standalone_embeddings.py'}:
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'))
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(item.name for item in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.add(node.module)
                if node.module in (None, 'hub_runtime'):
                    imports.update(item.name for item in node.names)
        for module in imports:
            root = module.removeprefix('hub_runtime.').split('.')[0]
            assert root not in {'api', 'app', 'flask', 'waitress', 'standalone', 'standalone_embeddings'}, (
                path,
                module,
            )


def test_linux_example_runs_without_models(tmp_path):
    source = ROOT / 'config/model-hub.example.json'
    template = json.loads(source.read_text())
    assert template['server']['host'] == '127.0.0.1'
    assert template['remote_embeddings']['url'] is None
    assert template['remote_embeddings']['token'] is None
    assert template['paddle']['enabled'] is False
    file = tmp_path / 'model-hub.json'
    file.write_text(json.dumps(template))
    hub = create_hub(load_config(file))
    try:
        assert hub.embeddings.resolve('bge-m3') == 'bge-m3:cls512'
        assert hub.embeddings.status()['jobs'] == []
        assert hub.embeddings.health()[1] == 503
        assert not any(item['loaded'] for item in hub.listed())
    finally:
        hub.close()


@pytest.mark.parametrize(
    ('models', 'error'),
    [
        ({'unknown': {}}, 'Unknown model'),
        ({'bge-m3:cls1024': {'startup_timeout': 5}}, 'startup_timeout'),
        ({'bge-m3:cls512': {'engine': 'flm'}}, 'Duplicate model'),
    ],
)
def test_config_errors_are_detected_before_model_start(models, error):
    with pytest.raises(ValueError, match=error):
        create_hub({'models': models})
