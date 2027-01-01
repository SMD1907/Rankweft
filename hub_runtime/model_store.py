"""Start isolated model preparation without importing model libraries into the Hub."""

import os
import subprocess
from pathlib import Path

from .bulk import ROOT
from .install import check_sdk_overlap, interpreter, isolated_path


def model_roots(config):
    embedding = (
        config.get('embeddings', {}).get('model_dir') or os.getenv('NPU_EMBEDDING_DIR') or ROOT / 'bge-m3'
    )
    reranker = config.get('reranker', {}).get('model_dir') or os.getenv('NPU_MODEL_DIR') or ROOT / 'model'
    embedding, reranker = (Path(path).expanduser().resolve() for path in (embedding, reranker))
    if embedding.is_relative_to(reranker) or reranker.is_relative_to(embedding):
        raise ValueError('Embedding and reranker model directories overlap')
    for root in (embedding, reranker):
        if root == root.parent:
            raise ValueError('The filesystem root cannot be used as a model directory')
        check_sdk_overlap(root, os.environ)
    return embedding, reranker


def environment_python():
    configured = os.getenv('RANKWEFT_MODEL_PYTHON')
    if configured:
        # Resolving the interpreter symlink would bypass the virtual environment.
        return Path(configured).expanduser().absolute()
    return interpreter(isolated_path(os.environ).resolve())


def stop_process(process):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def child_environment():
    env = os.environ.copy()
    if 'MODEL_HUB_ORIGINAL_LD_LIBRARY_PATH' in env:
        original = env.pop('MODEL_HUB_ORIGINAL_LD_LIBRARY_PATH')
        env.pop('LD_LIBRARY_PATH', None)
        if original:
            env['LD_LIBRARY_PATH'] = original
    for key in (
        'MODEL_ADMIN_TOKEN',
        'MODEL_HUB_API_TOKEN',
        'MODEL_HUB_ADMIN_TOKEN',
        'MODEL_HUB_REMOTE_EMBED_TOKEN',
    ):
        env.pop(key, None)
    return env


def run_child(command, *, cancelled=None, label='Model preparation'):
    process = subprocess.Popen(command, cwd=ROOT, env=child_environment())
    try:
        while True:
            if cancelled is not None and cancelled.is_set():
                raise RuntimeError('Model download cancelled during shutdown')
            try:
                code = process.wait(timeout=0.25)
                break
            except subprocess.TimeoutExpired:
                pass
    except BaseException:
        stop_process(process)
        raise
    if code:
        raise RuntimeError(f'{label} failed (exit {code}); see the log and retry ./rankweft pull <model>')


def run_download(root, family, *, lengths=(), dynamic=False, cancelled=None):
    python = environment_python()
    if not python.is_file():
        raise FileNotFoundError(f'Model preparation Python missing: {python}. Run ./rankweft install')
    command = [str(python), '-u', '-m', 'scripts.model_download', family, '--model-dir', str(root)]
    if dynamic:
        command.append('--dynamic')
    else:
        for length in lengths:
            command.extend(('--length', str(length)))
    run_child(command, cancelled=cancelled)


def run_flm_pull(executable, model, *, cancelled=None):
    run_child([executable, 'pull', model], cancelled=cancelled, label='FLM model download')


def prepare_flm(spec, cancelled):
    run_flm_pull(spec.graph, spec.name, cancelled=cancelled)


def prepare_embedding(root, spec, cancelled):
    run_download(
        root,
        'embedding',
        lengths=(spec.seq,) if spec.backend != 'cuda' else (),
        dynamic=spec.backend == 'cuda',
        cancelled=cancelled,
    )


def prepare_reranker(root, spec, cancelled):
    run_download(root, 'reranker', cancelled=cancelled)


def prepare_standalone_embedding(root, backend, cancelled):
    if backend == 'npu':
        configured = os.getenv('EMBEDDING_NPU_GRAPH')
        if configured:
            if not Path(configured).expanduser().is_file():
                raise FileNotFoundError(f'Configured NPU graph not found: {configured}')
            return
        if (root / 'bge-m3.onnx').is_file():
            return
        run_download(root, 'embedding', lengths=(1024,), cancelled=cancelled)
        os.environ['EMBEDDING_NPU_GRAPH'] = str(root / 'onnx/bge-m3-b1-s1024.onnx')
    elif backend == 'cpu':
        candidates = (root / 'onnx/model.onnx', root / 'model.onnx', root / 'bge-m3-dynamic.onnx')
        if not any(path.is_file() for path in candidates):
            run_download(root, 'standalone-cpu', cancelled=cancelled)


def prepare_standalone_reranker(root, cancelled):
    if not (root / 'onnx/model_static128.onnx').is_file():
        run_download(root, 'reranker', cancelled=cancelled)
