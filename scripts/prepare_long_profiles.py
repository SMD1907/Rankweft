"""Specialize the dynamic BGE-M3 ONNX for the Hub's NPU and CUDA profiles."""

import argparse
from pathlib import Path

from onnx import TensorProto, helper

from hub_runtime.bulk import model_dir
from hub_runtime.contracts import DIMENSIONS, PROFILE_LENGTHS
from scripts.onnx_profiles import load_dynamic, publish


def prepare(root, length=None, batch=1):
    graph = load_dynamic(root, length=length, batch=batch)
    (hidden,) = graph.graph.output
    if hidden.name != 'last_hidden_state' or hidden.type.tensor_type.shape.dim[-1].dim_value != DIMENSIONS:
        raise ValueError('Expected BGE-M3 last_hidden_state')
    graph.graph.initializer.append(helper.make_tensor('cls_index', TensorProto.INT64, [], [0]))
    graph.graph.node.append(helper.make_node('Gather', [hidden.name, 'cls_index'], ['embedding'], axis=1))
    del graph.graph.output[:]
    graph.graph.output.append(
        helper.make_tensor_value_info(
            'embedding', TensorProto.FLOAT, [batch if length is not None else 'batch_size', DIMENSIONS]
        )
    )

    # Keep the graph beside the original external data so ONNX can resolve
    # its relative filename without duplicating or linking multi-GB weights.
    filename = 'bge-m3-cls-dynamic.onnx' if length is None else f'bge-m3-b{batch}-s{length}.onnx'
    return publish(graph, root / 'onnx' / filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=model_dir())
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        '--length',
        type=int,
        choices=PROFILE_LENGTHS,
        action='append',
        help='Prepare one or more static NPU profiles (default: 512)',
    )
    group.add_argument('--dynamic', action='store_true', help='Prepare the dynamic CUDA CLS graph')
    args = parser.parse_args()
    for length in [None] if args.dynamic else args.length or [512]:
        print(prepare(args.model_dir, length))


if __name__ == '__main__':
    main()
