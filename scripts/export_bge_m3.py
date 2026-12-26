"""Prepare a static XDNA graph from the original BAAI checkpoint (offline export)."""

import argparse
import os
import tempfile
from pathlib import Path

import onnx
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer


class DenseEmbedding(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, position_ids):
        hidden = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, return_dict=True
        ).last_hidden_state
        return nn.functional.normalize(hidden[:, 0, :], p=2, dim=-1)


def export(model, source: Path, destination: Path, length: int):
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    if (destination / f'bge-m3-b1-s{length}.onnx').exists():
        raise FileExistsError(destination / f'bge-m3-b1-s{length}.onnx')
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        work = Path(work)
        traced = work / 'dynamic.onnx'
        ready = work / 'ready'
        ready.mkdir()
        # Trace with symbolic sequence dimensions on a short example. The installed
        # model is static, but export never materializes an 8192×8192 attention matrix.
        ids = torch.full((1, 16), 42, dtype=torch.int32)
        names = ('input_ids', 'attention_mask', 'position_ids')
        with torch.inference_mode():
            torch.onnx.export(
                model,
                (ids, torch.ones_like(ids), torch.arange(2, 18, dtype=torch.int32)[None, :]),
                str(traced),
                input_names=list(names),
                output_names=['embedding'],
                dynamic_axes={name: {1: 'seq_length'} for name in names},
                opset_version=17,
                dynamo=False,
                external_data=True,
            )
        graph = onnx.load(traced, load_external_data=True)
        for value in graph.graph.input:
            axis = value.type.tensor_type.shape.dim[1]
            if axis.dim_param != 'seq_length':
                raise RuntimeError(f'Expected symbolic sequence axis for {value.name}')
            axis.dim_value = length
        target = ready / f'bge-m3-b1-s{length}.onnx'
        onnx.save_model(
            graph,
            target,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=target.name + '.data',
            convert_attribute=True,
        )
        onnx.checker.check_model(str(target))
        tokenizer.save_pretrained(ready)
        for item in ready.iterdir():
            os.replace(item, destination / item.name)
    return destination / target.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path, help='local BAAI/bge-m3 snapshot with FP32 weights')
    parser.add_argument('output_dir', type=Path, help='directory for the graph, weights and tokenizer')
    parser.add_argument(
        '--length',
        type=int,
        default=256,
        choices=[128, 256, 384, 512, 1024, 2048, 4096, 8192],
        help='STATIC NPU graph length, prefer 128/256; 8192 is extremely expensive',
    )
    args = parser.parse_args()
    model = AutoModel.from_pretrained(
        args.checkpoint,
        local_files_only=True,
        torch_dtype=torch.float32,
        attn_implementation='eager',
        add_pooling_layer=False,
    ).eval()
    if (
        model.config.model_type != 'xlm-roberta'
        or model.config.hidden_size != 1024
        or model.config.max_position_embeddings < 8194
        or model.config.pad_token_id != 1
    ):
        parser.error('checkpoint does not have the BGE-M3 XLM-R configuration')
    print(export(DenseEmbedding(model), args.checkpoint, args.output_dir, args.length))


if __name__ == '__main__':
    main()
