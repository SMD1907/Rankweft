"""BGE-M3 profile discovery and backend construction."""

from .bulk import model_dir
from .contracts import PROFILE_LENGTHS
from .manager import ModelManager, ModelSpec


def cuda_graph(root, precision):
    folder = root / 'onnx'
    if precision == 'fp16':
        folder /= 'cuda-fp16'
    return folder / 'bge-m3-cls-dynamic.onnx'


class EmbeddingHub(ModelManager):
    def __init__(self, root=None, factory=None, *, backend='npu', engine_settings=None, **kwargs):
        self.backend = backend
        self.engine_settings = engine_settings
        super().__init__(root=root or model_dir(), factory=factory, **kwargs)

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
            graph = root / 'profiles' / f'bge-m3-b1-s{length}.onnx'
            if graph.is_file():
                available = graph.with_suffix('.onnx.data').is_file() or graph.stat().st_size > 50_000_000
            else:
                graph = root / 'onnx' / graph.name
                available = graph.is_file() and (graph.parent / 'model.onnx_data').is_file()
            catalog[name] = ModelSpec(name, 'npu', 'optimized', str(graph), length, 1, available)
        return catalog

    def _build(self, spec):
        from .optimized import OptimizedBgeM3

        return OptimizedBgeM3(
            self.root, spec.backend, graph=spec.graph, token_limit=spec.seq, settings=self.engine_settings
        )
