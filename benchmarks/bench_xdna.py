"""Time fresh BGE-M3 embeddings over a private loopback Hub, including serialization."""

import argparse
import base64
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from hub_runtime.bulk import ROOT, model_dir
from hub_runtime.contracts import DIMENSIONS
from scripts.bge_pdf_chunks import chunks
from scripts.check_hardware import LOCAL_CONFIG, VITIS, require, server

PROFILE = 'bge-m3:cls1024'
WARMUP = 16


def select_texts(data, tok, length, count):
    """Keep distinct token sequences. Never pad, synthesize or recycle timing inputs."""
    texts, seen = [], set()
    for start in range(0, len(data), 32768):
        for _, _, text in chunks(data[start : start + 32768], tok, limit=length, overlap=0):
            ids = tuple(tok.encode(text).ids)
            if len(ids) != length or ids in seen:
                continue
            texts.append(text)
            seen.add(ids)
            if len(texts) == count:
                return texts
    raise RuntimeError(f'Found only {len(texts)} distinct inputs. Supply more text or reduce --count.')


def embed(call, texts, expected=None):
    response = call('/v1/embeddings', dict(model=PROFILE, input=texts, encoding_format='base64'))
    if expected is not None:
        require(
            response['usage']['prompt_tokens'] == expected,
            f'Expected {expected} tokens, got {response["usage"]["prompt_tokens"]}',
        )
    rows = response['data']
    require(response['variant'] == PROFILE and len(rows) == len(texts), 'Unexpected model or response size')
    vectors = []
    for i, row in enumerate(rows):
        vector = np.frombuffer(base64.b64decode(row['embedding'], validate=True), dtype='<f4')
        require(row['index'] == i and vector.size == DIMENSIONS, 'Invalid embedding order or dimensions')
        vectors.append(vector)
    vectors = np.stack(vectors)
    require(np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4), 'Invalid embedding values')
    return vectors


def summary(before, after, count, tokens, wall):
    require(
        all(after[k] - before[k] == count for k in ('runs', 'vectors'))
        and not after['cached']
        and not after['cache_hits'],
        'Expected fresh NPU inferences',
    )
    result = dict(
        vectors=count, input_tokens=tokens, seconds=wall, input_tokens_s=tokens / wall, cache_hits=0
    )
    if 'xdna' in after:
        delta = {k: v - before['xdna'][k] for k, v in after['xdna'].items()}
        full = count if tokens == count * 1024 else 0
        require((delta['full'], delta['masked']) == (full, count - full), 'Unexpected attention plan')
        result.update(
            full=full,
            masked=count - full,
            prepare_ms_per_vector=delta['prepare_ms'] / count,
            dispatch_ms_per_vector=delta['dispatch_ms'] / count,
        )
    return result


def measure(call, texts, args):
    start = time.perf_counter()
    embed(call, texts[:1], args.tokens)
    cold = time.perf_counter() - start
    health = call('/v1/embeddings/health')
    provider = VITIS if args.vitis else 'AMD Dynamic Dispatch'
    require(
        health['location'] == 'local'
        and provider in health['providers']
        and health['npu_assignment']['npu'] > 0,
        'No local NPU assignment',
    )
    print(f'First request {cold:.3f}s, {provider}, {health["npu_assignment"]}', flush=True)
    embed(call, texts[1:WARMUP], args.tokens * (WARMUP - 1))
    before = call('/api/status')['model_status']
    batches = [texts[i : i + args.batch] for i in range(WARMUP, len(texts), args.batch)]

    def request(batch):
        started = time.perf_counter()
        embed(call, batch, len(batch) * args.tokens)
        return (time.perf_counter() - started) * 1000

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        durations = list(pool.map(request, batches))
    wall = time.perf_counter() - start
    after = call('/api/status')['model_status']
    result = summary(before, after, args.count, args.tokens * args.count, wall)
    return dict(
        provider=provider,
        profile=PROFILE,
        first_request_s=cold,
        warmup_vectors=WARMUP,
        batch=args.batch,
        concurrency=args.concurrency,
        requests=len(batches),
        http_p50_ms=float(np.percentile(durations, 50)),
        http_p95_ms=float(np.percentile(durations, 95)),
        **result,
    )


def verify(texts, accelerated, candidates):
    from hub_runtime.optimized import OptimizedBgeM3

    os.environ.setdefault('EMBEDDING_CPU_THREADS', '4')
    os.environ['EMBEDDING_BATCH_SIZE'] = '1'
    reference = OptimizedBgeM3(model_dir(), 'cpu', token_limit=1024)
    try:
        cpu = np.stack(reference.encode(texts)[0])
    finally:
        reference.close()
    if candidates:
        from .quick_bge_2056 import verify_quality

        verify_quality(accelerated, cpu, candidates)
    else:
        cos = np.sum(cpu * accelerated, axis=1)
        require(min(cos) >= 0.99, 'Cosine below 0.99')
        print(f'CPU FP32 cosine on {len(cos)} inputs: min={min(cos):.6f}, median={np.median(cos):.6f}')


def run(args, texts, digest, tok):
    if args.vitis:
        os.environ.pop('RANKWEFT_XDNA_PROFILE', None)
    else:
        os.environ.setdefault('RANKWEFT_XDNA_PROFILE', str(ROOT / 'build/xdna-bge-m3'))
    # Keep the server and native worker in the memory guard's process group.
    with server(LOCAL_CONFIG, own_group=False) as call:
        result = measure(call, texts, args)
        print(json.dumps(dict(corpus_sha256=digest, **result), sort_keys=True), flush=True)
        if args.verify:
            if args.pdf_dir:
                from .quick_bge_2056 import quality_inputs, sample

                checks, candidates = quality_inputs(tok, 1024, sample(tok, 1024, args.pdf_dir), args.pdf_dir)
            else:
                checks, candidates = (
                    texts[:8] + ['Проверка поиска', 'Dense retrieval', '検索', '<pad> проверка'],
                    None,
                )
            npu = embed(call, checks)
        state = call('/api/unload', dict(model=PROFILE, wait=True))
        require(state['state'] == 'unloaded', 'Unload failed')
    if args.verify:
        verify(checks, npu, candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True, help='UTF-8 file or a directory of *.rst files')
    parser.add_argument('--tokens', type=int, choices=(128, 256, 512, 1023, 1024), default=1024)
    parser.add_argument('--count', type=int, default=720)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--vitis', action='store_true', help='Measure the cached VitisAI profile instead')
    parser.add_argument('--verify', action='store_true', help='Compare with the dynamic CPU FP32 graph')
    parser.add_argument('--pdf-dir', type=Path, help='Use the 12-query PDF suite with --verify')
    args = parser.parse_args()
    if not (1 <= args.count <= 4096 and 1 <= args.batch <= 32 and 1 <= args.concurrency <= 4):
        parser.error('Require count 1..4096, batch 1..32 and concurrency 1..4')
    if args.pdf_dir and not args.verify:
        parser.error('--pdf-dir requires --verify')
    files = sorted(args.corpus.rglob('*.rst')) if args.corpus.is_dir() else [args.corpus]
    data = '\n\n'.join(p.read_text(encoding='utf-8') for p in files)
    digest = hashlib.sha256(data.encode()).hexdigest()
    # AutoTokenizer configures normalization beyond raw tokenizer.json (e.g. trailing spaces).
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(model_dir()), local_files_only=True, use_fast=True
    ).backend_tokenizer
    tok.no_truncation()
    tok.no_padding()
    texts = select_texts(data, tok, args.tokens, args.count + WARMUP)
    print(f'{len(texts)} distinct texts of {args.tokens} tokens including warmup', flush=True)
    run(args, texts, digest, tok)


if __name__ == '__main__':
    main()
