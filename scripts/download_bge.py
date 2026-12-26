"""Download the pinned BGE-M3 tokenizer and ONNX files on any supported host."""

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_FILES = [
    'config.json',
    'tokenizer.json',
    'tokenizer_config.json',
    'special_tokens_map.json',
    'sentencepiece.bpe.model',
]
MIN_WEIGHT_BYTES = 1_000_000_000


def require_file(path, kind, minimum=1):
    # snapshot_download can return a partially populated local directory offline.
    if not path.is_file() or path.stat().st_size < minimum:
        raise RuntimeError(f'Incomplete {kind} download: {path}. Check connectivity and retry.')


def download_graph(root, repo, revision, graph, weights):
    print(f'Downloading {repo} to {root}', flush=True)
    snapshot_download(repo, revision=revision, local_dir=root, allow_patterns=[graph, weights])
    require_file(root / graph, 'ONNX')
    require_file(root / weights, 'ONNX', MIN_WEIGHT_BYTES)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'graph',
        choices=('fp32', 'npu', 'all', 'cpu'),
        help='fp32 for Hub and CUDA, npu for the standalone AMD graph, cpu is an alias for fp32',
    )
    parser.add_argument('--model-dir', type=Path, default=os.getenv('NPU_EMBEDDING_DIR') or ROOT / 'bge-m3')
    args = parser.parse_args(argv)
    root = args.model_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        'BAAI/bge-m3',
        revision='5617a9f61b028005a4858fdac845db406aefb181',
        local_dir=root,
        allow_patterns=TOKENIZER_FILES,
    )
    for name in TOKENIZER_FILES:
        require_file(root / name, 'tokenizer')
    if args.graph in ('fp32', 'cpu', 'all'):
        download_graph(
            root,
            'newtechstudio/bge-m3-onnx',
            '27060a1b6b4a98504d7e19da17a3fc2e37526540',
            'onnx/model.onnx',
            'onnx/model.onnx_data',
        )
    if args.graph in ('npu', 'all'):
        download_graph(
            root,
            'amd/bge-m3-onnx',
            'e634286285c64d430ab61b455e13a3721a16b699',
            'bge-m3.onnx',
            'bge-m3.onnx.data',
        )


if __name__ == '__main__':
    main()
