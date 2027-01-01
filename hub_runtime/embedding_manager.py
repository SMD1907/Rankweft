"""BGE-M3 profile discovery and backend construction."""

import os
from pathlib import Path

from .bulk import ROOT, model_dir
from .contracts import PROFILE_LENGTHS
from .manager import ModelManager, ModelSpec
from .xdna_plans import has_short_plans

XDNA_RUNNER = ROOT / 'build/xdna/target/release/rankweft-xdna'


def cuda_graph(root, precision):
    folder = root / 'onnx'
    if precision == 'fp16':
        folder /= 'cuda-fp16'
    return folder / 'bge-m3-cls-dynamic.onnx'


class EmbeddingHub(ModelManager):
    def __init__(self, root=None, factory=None, *, backend='npu', engine_settings=None, **kwargs):
        self.backend = backend
        self.engine_settings = engine_settings
        self.xdna_profile = os.getenv('RANKWEFT_XDNA_PROFILE')
        super().__init__(root=root or model_dir(), factory=factory, **kwargs)

    def _is_ready(self):
        # Native workers can exit independently. A later request may load a fresh session.
        return super()._is_ready() and getattr(self._engine, 'alive', True)

    def _can_prepare(self, spec):
        # FP16 and XDNA need their own verified exports; never silently substitute FP32.
        precision = (self.engine_settings or {}).get('cuda_precision', 'fp32')
        return super()._can_prepare(spec) and not (spec.backend == 'cuda' and precision == 'fp16')

    def catalog(self):
        root = self.root
        catalog = {}
        for length in PROFILE_LENGTHS:
            name = f'bge-m3:cls{length}'
            if self.backend == 'cuda':
                precision = (self.engine_settings or {}).get('cuda_precision', 'fp32')
                graph = cuda_graph(root, precision)
                catalog[name] = ModelSpec(
                    name,
                    'cuda',
                    'onnx',
                    str(graph),
                    length,
                    None,
                    graph.is_file() and (graph.parent / 'model.onnx_data').is_file(),
                )
                continue
            if self.backend == 'npu' and length == 1024 and self.xdna_profile:
                folder = Path(self.xdna_profile).expanduser().resolve()
                available = (
                    os.access(XDNA_RUNNER, os.X_OK)
                    and (root / 'onnx/model.onnx_data').is_file()
                    and all(
                        (folder / f).is_file()
                        for f in (
                            'meta.json',
                            'full.json',
                            'weights.sha256',
                            'offsets.txt',
                            'tokenizer.json',
                            'tokenizer-digests.json',
                        )
                    )
                )
                try:
                    has_short_plans(folder)
                except RuntimeError:
                    available = False
                catalog[name] = ModelSpec(
                    name, 'npu', 'xdna', str(folder / 'meta.json'), length, 1, available
                )
                continue
            graph = root / 'profiles' / f'bge-m3-b1-s{length}.onnx'
            if graph.is_file():
                available = graph.with_suffix('.onnx.data').is_file() or graph.stat().st_size > 50_000_000
            else:
                graph = root / 'onnx' / graph.name
                available = graph.is_file() and (graph.parent / 'model.onnx_data').is_file()
            catalog[name] = ModelSpec(name, 'npu', 'optimized', str(graph), length, 1, available)
        return catalog

    def _build(self, spec):
        if spec.engine == 'xdna':
            from .xdna import XdnaBgeM3 as Engine
        else:
            from .optimized import OptimizedBgeM3 as Engine

        return Engine(
            self.root, spec.backend, graph=spec.graph, token_limit=spec.seq, settings=self.engine_settings
        )
