"""Shared NPU inference for the Hub and the standalone reranker."""

import math
import os
import threading
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from .contracts import RANK_LENGTH as SEQ
from .contracts import RANK_MODEL as MODEL_NAME
from .npu_runtime import VITIS, open_session, verified_mixed_warmup

ROOT = Path(os.environ.get('NPU_MODEL_DIR', str(Path(__file__).resolve().parents[1] / 'model'))).expanduser()


def start_session(root=ROOT, model=None):
    model = Path(model) if model else root / 'onnx/model_static128.onnx'
    cache = root / 'cache'
    session, report = open_session(model, cache, allow_cpu_ops=True)
    inputs = session.get_inputs()
    if {item.name for item in inputs} != {'input_ids', 'attention_mask'}:
        raise RuntimeError(f'Неожиданные входы ONNX: {[item.name for item in inputs]}')
    if any(item.shape != [1, SEQ] or item.type != 'tensor(int64)' for item in inputs):
        raise RuntimeError(f'Модель должна иметь статические входы int64 [1,{SEQ}]')

    tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    encoded = tokenizer(
        'Что такое NPU?',
        'NPU ускоряет нейросетевые вычисления.',
        return_tensors='np',
        padding='max_length',
        truncation=True,
        max_length=SEQ,
    )
    feeds = {item.name: encoded[item.name].astype(np.int64, copy=False) for item in inputs}

    def warmup():
        if not np.isfinite(session.run(None, feeds)[0]).all():
            raise RuntimeError('NPU warmup: non-finite output')

    providers, _ = verified_mixed_warmup(session, report, warmup)
    print(f'[npu] model={MODEL_NAME}, seq={SEQ}, providers={providers}, cache={cache}', flush=True)
    return tokenizer, session, inputs, providers


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1 + exp)


class Reranker:
    def __init__(self, tokenizer, session, inputs, providers):
        self.tokenizer = tokenizer
        self.session = session
        self.inputs = inputs
        self.providers = providers
        self.lock = threading.Lock()

    def status(self):
        return {
            'model': MODEL_NAME,
            'backend': 'npu',
            'providers': self.providers,
            'npu_assigned': VITIS in self.providers,
            'seq_length': SEQ,
            'batch_size': 1,
        }

    def close(self, wait=True):
        self.session = None

    def rank(self, body):
        query, documents = body.get('query'), body.get('documents')
        if not isinstance(query, str) or not 1 <= len(query) <= 4096:
            raise ValueError('query must be a non-empty string (<=4096 chars)')
        if not isinstance(documents, list) or len(documents) > 256:
            raise ValueError('documents must be a list (<=256 items)')
        if body.get('model', MODEL_NAME) != MODEL_NAME:
            raise ValueError('Unsupported model')
        top_n = body.get('top_n')
        if top_n is not None and (type(top_n) is not int or top_n < 0):
            raise ValueError('top_n must be a non-negative integer')
        plain_docs = []
        for d in documents:
            text = d if isinstance(d, str) else d.get('text') if isinstance(d, dict) else None
            if not isinstance(text, str) or len(text) > 50000:
                raise ValueError('document must be a string or {"text": string}, <=50000 chars')
            plain_docs.append(text)
        if top_n == 0:
            return {'model': MODEL_NAME, 'results': []}
        start = time.perf_counter()
        scores = {}
        unique_docs = list(dict.fromkeys(plain_docs))
        # The existing batch=1 NPU graph is serialized to avoid contention.
        for start_index in range(0, len(unique_docs), 16):
            batch = unique_docs[start_index : start_index + 16]
            encoded = self.tokenizer(
                [query] * len(batch),
                batch,
                return_tensors='np',
                padding='max_length',
                truncation=True,
                max_length=SEQ,
            )
            arrays = {item.name: encoded[item.name].astype(np.int64, copy=False) for item in self.inputs}
            with self.lock:
                for row, doc in enumerate(batch):
                    feeds = {name: values[row : row + 1] for name, values in arrays.items()}
                    logit = float(self.session.run(None, feeds)[0].reshape(-1)[0])
                    if not math.isfinite(logit):
                        raise RuntimeError('Non-finite reranker logit')
                    scores[doc] = sigmoid(logit)
        result = [
            {'index': index, 'relevance_score': scores[doc], 'document': {'text': doc}}
            for index, doc in enumerate(plain_docs)
        ]
        result.sort(key=lambda item: item['relevance_score'], reverse=True)
        if top_n is not None:
            result = result[:top_n]
        elapsed = round((time.perf_counter() - start) * 1000, 1)
        print(f'[npu] rerank: docs={len(documents)}, runs={len(scores)}, time_ms={elapsed}', flush=True)
        return {'model': MODEL_NAME, 'results': result}
