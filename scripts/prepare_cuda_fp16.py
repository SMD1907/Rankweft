"""Export a separate FP16 CUDA graph from the local BGE-M3 CLS graph."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnxruntime.transformers.onnx_model import OnnxModel

from hub_runtime.bulk import model_dir
from hub_runtime.configuration import load_config
from hub_runtime.embedding_manager import cuda_graph
from scripts.prepare_long_profiles import prepare


def verification_inputs(root):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    short = tokenizer(
        [
            'Как работает поиск по документам?',
            'Скорость индексации PDF и формулы сопротивления.',
            'A sample about CUDA matrix multiplication.',
            '次元削減とベクトル検索',
        ],
        padding=True,
        return_tensors='np',
    )
    yield {key: short[key] for key in ('input_ids', 'attention_mask')}

    prefix = 'Тест длинного входа для поиска по технической документации. ' * 360
    ids = tokenizer.encode(prefix, add_special_tokens=False, verbose=False)
    suffixes = ['Квантовый алгоритм поиска', 'Чай с вареньем']
    rows = []
    for suffix in suffixes:
        end = tokenizer.encode(suffix, add_special_tokens=False)
        row = tokenizer.build_inputs_with_special_tokens(ids[: 1022 - len(end)] + end)
        if len(row) != 1024:
            raise RuntimeError(f'Expected a 1024-token BGE-M3 verification input, got {len(row)}')
        rows.append(row)
    tokens = np.asarray(rows, dtype=np.int64)
    yield {'input_ids': tokens, 'attention_mask': np.ones_like(tokens)}


def verify(root, fp32, fp16, provider):
    import onnxruntime as ort

    if provider == 'CUDAExecutionProvider':
        ort.preload_dlls()
    if provider not in ort.get_available_providers():
        raise RuntimeError(f'{provider} is unavailable')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    feeds = list(verification_inputs(root))
    outputs = []
    for graph in (fp32, fp16):
        session = ort.InferenceSession(str(graph), sess_options=options, providers=[provider])
        session.disable_fallback()
        if session.get_providers()[0] != provider:
            raise RuntimeError(f'{graph.name} did not initialize {provider}')
        results = []
        for feed in feeds:
            value = np.asarray(session.run(['embedding'], feed)[0], dtype=np.float32)
            lengths = np.linalg.norm(value, axis=1, keepdims=True)
            if (
                value.shape != (len(feed['input_ids']), 1024)
                or not np.isfinite(lengths).all()
                or (lengths == 0).any()
            ):
                raise RuntimeError(f'{graph} returned invalid embeddings')
            results.append(value / lengths)
        outputs.append(results)
        del session
    similarities = np.concatenate([np.sum(a * b, axis=1) for a, b in zip(*outputs, strict=True)])
    print(
        f'{provider}: FP32/FP16 cosine min={similarities.min():.6f}, '
        f'median={np.median(similarities):.6f}, vectors={len(similarities)}',
        flush=True,
    )
    if similarities.min() < 0.997:
        raise RuntimeError('FP16 minimum cosine is below 0.997')


def export_fp16(source, target):
    # Path-based shape inference supports external weights above 2 GB. Keep
    # the graph beside its weights and close the handle before ONNX opens it.
    with NamedTemporaryFile(dir=source.parent, suffix='.onnx', delete=False) as handle:
        inferred = Path(handle.name)
    try:
        onnx.shape_inference.infer_shapes_path(str(source), str(inferred))
        graph = onnx.load(inferred)
    finally:
        inferred.unlink(missing_ok=True)
    model = OnnxModel(convert_float_to_float16(graph, keep_io_types=True, disable_shape_infer=True))
    model.topological_sort()
    onnx.save_model(
        model.model,
        str(target),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location='model.onnx_data',
        size_threshold=1024,
    )
    onnx.checker.check_model(str(target))


def prepare_fp16(root, provider=None):
    source = cuda_graph(root, 'fp32')
    target = cuda_graph(root, 'fp16')
    if target.parent.exists():
        if target.is_file() and (target.parent / 'model.onnx_data').is_file():
            if provider:
                verify(root, source, target, provider)
            return target
        raise FileExistsError(f'Incomplete FP16 directory: {target.parent}')
    if not source.is_file():
        prepare(root)
    with TemporaryDirectory(dir=source.parent, prefix='.fp16-') as temporary:
        package = Path(temporary) / target.parent.name
        package.mkdir()
        candidate = package / target.name
        export_fp16(source, candidate)
        if provider:
            verify(root, source, candidate, provider)
        package.rename(target.parent)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument('--config', type=Path, help='Read embeddings.model_dir from a Hub JSON file')
    paths.add_argument('--model-dir', type=Path)
    parser.add_argument(
        '--verify', choices=('cpu', 'cuda'), help='Compare FP32 and FP16 vectors before publishing'
    )
    args = parser.parse_args()
    settings = load_config(args.config).get('embeddings', {}) if args.config else {}
    root = Path(args.model_dir or settings.get('model_dir', model_dir())).resolve()
    provider = {'cpu': 'CPUExecutionProvider', 'cuda': 'CUDAExecutionProvider'}.get(args.verify)
    print(prepare_fp16(root, provider))


if __name__ == '__main__':
    main()
