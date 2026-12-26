#!/usr/bin/env python3
"""OPTIONAL offline graph export. Requires original BAAI/bge-m3 HF checkpoint.

This is NOT run by the model server or its installer. Use an isolated Python
export environment with torch, onnx, transformers 4.x. AMD NPU compilation
compatibility and speed must be verified on the target machine.

Examples:
  python -m scripts.export_hub_profiles --checkpoint /path/to/original/hf-checkpoint \
    --output bge-m3/profiles --shapes 1x128,1x256,4x256,8x256

  # Experimental, may not compile on Ryzen AI NPU:
  python -m scripts.export_hub_profiles --checkpoint /path/to/hf-checkpoint \
    --shapes 1x8192 --experimental-npu8192
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path


def write_profile(model, output, batch, length):
    import onnx
    import torch
    from torch import nn

    class Dense(nn.Module):
        def __init__(self, bert):
            super().__init__()
            self.bert = bert

        def forward(self, input_ids, attention_mask, position_ids):
            result = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                return_dict=True,
            ).last_hidden_state
            return nn.functional.normalize(result[:, 0, :], p=2, dim=-1)

    target = output / f'bge-m3-b{batch}-s{length}.onnx'
    if target.exists():
        print(f'[export] already exists (not overwriting): {target}', flush=True)
        return
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        tmp = Path(tmp)
        temp_graph = tmp / 'dynamic.onnx'
        ids = torch.full((batch, 16), 42, dtype=torch.int64)
        mask = torch.ones_like(ids)
        positions = torch.arange(2, 18, dtype=torch.int64).repeat(batch, 1)
        with torch.inference_mode():
            torch.onnx.export(
                Dense(model),
                (ids, mask, positions),
                str(temp_graph),
                input_names=['input_ids', 'attention_mask', 'position_ids'],
                output_names=['embedding'],
                opset_version=17,
                dynamic_axes={
                    'input_ids': {0: 'batch_size', 1: 'seq_length'},
                    'attention_mask': {0: 'batch_size', 1: 'seq_length'},
                    'position_ids': {0: 'batch_size', 1: 'seq_length'},
                    'embedding': {0: 'batch_size'},
                },
                external_data=True,
                dynamo=False,
            )
        graph = onnx.load(str(temp_graph), load_external_data=True)
        for value in graph.graph.input:
            dims = value.type.tensor_type.shape.dim
            if len(dims) != 2 or dims[0].dim_param != 'batch_size' or dims[1].dim_param != 'seq_length':
                raise RuntimeError(f'Dynamic axes were not retained for {value.name}')
            dims[0].dim_value = batch
            dims[1].dim_value = length
        data_name = target.name + '.data'
        onnx.save_model(
            graph,
            str(tmp / target.name),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=data_name,
            size_threshold=0,
            convert_attribute=False,
        )
        onnx.checker.check_model(str(tmp / target.name))
        # Commit external tensors before the ONNX graph, preventing a half-valid profile.
        if not (tmp / data_name).exists():
            raise RuntimeError('External tensor file missing after export')
        os.replace(tmp / data_name, output / data_name)
        os.replace(tmp / target.name, target)
    print(f'[export] completed {batch}x{length}: {target}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--checkpoint',
        type=Path,
        required=True,
        help='original HF checkpoint with model.safetensors (~2.3GB), not the ONNX graph',
    )
    parser.add_argument('--output', type=Path, default=Path('bge-m3/profiles'))
    parser.add_argument('--shapes', default='1x128,1x256,4x256,8x256')
    parser.add_argument(
        '--experimental-npu8192',
        action='store_true',
        help='Explicitly allow single-sample 8192-token NPU graph export; '
        'compilation is NOT guaranteed and may use a lot of RAM',
    )
    args = parser.parse_args()
    shapes = []
    for item in args.shapes.split(','):
        try:
            b, seq = map(int, item.lower().split('x'))
        except ValueError:
            parser.error(f'Invalid shape {item}; use 1x128,4x256')
        if b not in (1, 2, 4, 8) or seq not in (128, 256, 384, 512, 8192):
            parser.error('Allowed batches 1/2/4/8, lengths 128/256/384/512/8192')
        if seq == 8192 and (b != 1 or not args.experimental_npu8192):
            parser.error(
                '8192 requires shape 1x8192 and --experimental-npu8192; AMD NPU compilation is not guaranteed'
            )
        shapes.append((b, seq))
    checkpoint = args.checkpoint.expanduser().resolve()
    if not (checkpoint / 'config.json').exists() or not any(checkpoint.glob('*.safetensors')):
        parser.error('Original HF config and safetensors checkpoint are missing (ONNX file is not enough)')
    args.output.mkdir(parents=True, exist_ok=True)
    from transformers import AutoModel

    model = AutoModel.from_pretrained(
        str(checkpoint), local_files_only=True, attn_implementation='eager', add_pooling_layer=False
    ).eval()
    if model.config.model_type != 'xlm-roberta' or model.config.hidden_size != 1024:
        parser.error('Unexpected model checkpoint (expected XLM-R BGE-M3, 1024 dims)')
    if any(seq == 8192 for _, seq in shapes):
        if int(getattr(model.config, 'max_position_embeddings', 0)) < 8194:
            parser.error('Checkpoint does not support the full 8192-token context')
        print(
            '[export] WARNING: Experimental NPU [1,8192] may fail Vitis AI compilation, '
            'run out of memory, or be slower than CPU. Keep your working [1,512] graph!',
            flush=True,
        )
    print(
        f'[export] {len(shapes)} profiles requested; every profile has its own ~2.3GB '
        'weights and may require minutes of NPU compilation.',
        flush=True,
    )
    for batch, length in shapes:
        print(f'[export] exporting batch={batch} seq={length}', flush=True)
        write_profile(model, args.output, batch, length)
    print('[export] done. ONNX graph validation is not NPU compilation/benchmark.', flush=True)


if __name__ == '__main__':
    main()
