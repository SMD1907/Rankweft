import io
import tarfile

import pytest

from scripts.source_release import MANIFEST, archive, check_links, collect


def make_manifest(root, name):
    (root / MANIFEST).parent.mkdir(exist_ok=True)
    (root / MANIFEST).write_text('\n'.join(sorted((MANIFEST, name))) + '\n')


@pytest.mark.parametrize(
    'name', ['model/tokenizer.json', 'model-hub.json', 'test.onnx', '.env', 'data.pdf', 'AGENTS.md']
)
def test_local_files_are_rejected_even_when_listed(tmp_path, name):
    path = tmp_path / name
    path.parent.mkdir(exist_ok=True)
    path.touch()
    make_manifest(tmp_path, name)
    with pytest.raises(ValueError, match='Invalid public path'):
        collect(tmp_path)


def test_archive_is_reproducible_and_excludes_unlisted_files(tmp_path):
    make_manifest(tmp_path, 'run')
    command = tmp_path / 'run'
    command.write_text('test')
    command.chmod(0o755)
    (tmp_path / 'model-hub.json').write_text('private')
    first = archive(tmp_path, collect(tmp_path))
    command.touch()
    assert first == archive(tmp_path, collect(tmp_path))
    with tarfile.open(fileobj=io.BytesIO(first)) as bundle:
        assert bundle.getnames() == ['rankweft/run', 'rankweft/scripts/release-files.txt']
        assert bundle.getmember('rankweft/run').mode == 0o755


def test_link_to_private_file_is_rejected(tmp_path):
    make_manifest(tmp_path, 'README.md')
    (tmp_path / 'private').write_text('secret')
    (tmp_path / 'README.md').symlink_to(tmp_path / 'private')
    with pytest.raises(ValueError, match='Invalid public path'):
        collect(tmp_path)
    with pytest.raises(ValueError, match='missing public link'):
        check_links({'README.md': b'[guide](docs/missing.md)'})


def test_source_archive_excludes_local_secrets(tmp_path):
    make_manifest(tmp_path, 'secret.txt')
    (tmp_path / 'secret.txt').write_text('github_pat_' + 'x' * 50)
    with pytest.raises(ValueError, match='possible secret'):
        collect(tmp_path)


def test_no_absolute_names_in_release_manifest(tmp_path):
    path = tmp_path / 'allowed.txt'
    path.touch()
    make_manifest(tmp_path, str(path))
    with pytest.raises(ValueError, match='Invalid public path'):
        collect(tmp_path)


def test_release_validates_local_headings_and_explicit_anchors():
    files = {
        'README.md': '[section](docs/start.md#первый-запуск)'.encode(),
        'docs/start.md': '## Первый запуск\n<a id="legacy"></a>\n[old](#legacy)'.encode(),
    }
    check_links(files)
    files['README.md'] = b'[gone](docs/start.md#obsolete)'
    with pytest.raises(ValueError, match='obsolete'):
        check_links(files)
