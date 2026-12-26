"""Prepare the BGE reranker for NPU inference without copying external weights."""

import argparse
from pathlib import Path

from onnx import TensorProto

from hub_runtime.bulk import ROOT
from hub_runtime.contracts import RANK_LENGTH
from scripts.onnx_profiles import load_dynamic, publish

REPOSITORY = 'onnx-community/bge-reranker-v2-m3-ONNX'
REVISION = '6f5ff65298512715a1e669753bc754d2bc8f367b'


def download(root):
    from huggingface_hub import snapshot_download

    files = [
        'config.json',
        'tokenizer.json',
        'tokenizer_config.json',
        'special_tokens_map.json',
        'sentencepiece.bpe.model',
        'onnx/model.onnx',
        'onnx/model.onnx_data',
    ]
    if any((root / name).exists() for name in files) or (root / 'onnx/model_static128.onnx').exists():
        raise FileExistsError('Model files already present. Omit --download or use a fresh --model-dir.')
    snapshot_download(REPOSITORY, revision=REVISION, local_dir=root, allow_patterns=files)


def prepare(root):
    graph = load_dynamic(root, length=RANK_LENGTH)
    (output,) = graph.graph.output
    tensor = output.type.tensor_type
    dims = tensor.shape.dim
    if (
        output.name != 'logits'
        or tensor.elem_type != TensorProto.FLOAT
        or len(dims) != 2
        or dims[1].dim_value != 1
    ):
        raise ValueError('Expected a single float32 logit per pair')
    dims[0].dim_value = 1
    return publish(graph, root / 'onnx' / f'model_static{RANK_LENGTH}.onnx')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'model')
    parser.add_argument('--download', action='store_true', help='Fetch the pinned ONNX and tokenizer first')
    args = parser.parse_args()
    if args.download:
        download(args.model_dir)
    print(prepare(args.model_dir))


if __name__ == '__main__':
    main()
