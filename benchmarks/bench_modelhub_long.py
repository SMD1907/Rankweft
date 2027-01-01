#!/usr/bin/env python3
"""Full-context BGE-M3 HTTP benchmark (512/2048/4096/8192 tokens).

Uses only Python's standard library. The hub loads models one by one. It measures
*actual* input tokens, not estimated word counts, checks embedding dimensions,
asserts no silent truncation, and tests rejection at context_limit+1.

The Hub exposes bge-m3:cls512 and bge-m3:cls1024. Longer contexts can be
measured only against a server that supplies them.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import statistics
import struct
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def request_json(base, path, body=None, timeout=60):
    headers = {'Accept': 'application/json'}
    data = None
    if body is not None:
        headers['Content-Type'] = 'application/json'
        data = json.dumps(body, ensure_ascii=False).encode('utf-8')
    req = Request(
        base.rstrip('/') + path, data=data, headers=headers, method='POST' if body is not None else 'GET'
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except HTTPError as exc:
        message = exc.read(2000).decode('utf8', 'replace')
        raise RuntimeError(f'HTTP {exc.code} for {path}: {message}') from exc


def tokenizer_count(base, model, text):
    result = request_json(base, '/api/tokenize', {'model': model, 'input': [text]}, timeout=60)
    if result.get('truncation') is not False or result.get('includes_special_tokens') is not True:
        raise RuntimeError('Hub tokenizer did not confirm no truncation with special tokens')
    counts = result.get('token_counts')
    if not isinstance(counts, list) or len(counts) != 1 or not isinstance(counts[0], int):
        raise RuntimeError(f'Invalid /api/tokenize response: {result}')
    return counts[0]


def construct_exact(base, model, tokens, sample):
    """Generate a text with exactly tokens BGE-M3 tokens (including BOS/EOS).

    Repeats a readable passage and fills the final token gap using a verified
    single-token word. Every candidate is checked against the hub tokenizer.
    """
    prefix = f'Document {sample:06d}. The retrieval benchmark analyses a lengthy report. '
    passage = (
        'An investigation presents requirements, methods, citations, evidence, '
        'tables and conclusions across several sections. '
    )
    size_cache = {}

    def candidate(n):
        return prefix + passage * n

    def count(n):
        if n not in size_cache:
            size_cache[n] = tokenizer_count(base, model, candidate(n))
        return size_cache[n]

    if count(0) > tokens:
        raise RuntimeError('Benchmark prefix exceeds requested length')
    lo, hi = 0, 1
    while count(hi) <= tokens:
        lo, hi = hi, hi * 2
        if hi > 32768:
            raise RuntimeError('Could not construct long text')
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if count(mid) <= tokens:
            lo = mid
        else:
            hi = mid
    text = candidate(lo)
    missing = tokens - count(lo)
    if not missing:
        return text
    # For XLM-R these common space-separated words tokenize individually;
    # verify this for the loaded tokenizer rather than assuming an ID mapping.
    for filler in (' the', ' a', ' and', ' one', ' text', ' data', ' .'):
        trial = text + filler * missing
        if tokenizer_count(base, model, trial) == tokens:
            return trial
    # Some tokenizers can merge repetitive words. Search small adjustments
    # in sentence count before reporting a clear error instead of guessing.
    for n in range(max(0, lo - 3), lo + 1):
        text = candidate(n)
        missing = tokens - count(n)
        for filler in (' the', ' a', ' and', ' one', ' .'):
            trial = text + filler * missing
            if tokenizer_count(base, model, trial) == tokens:
                return trial
    raise RuntimeError(f'Failed to construct exactly {tokens} tokens without truncation')


def load(base, name, timeout, interval):
    print(f'[{name}] loading/compiling...', flush=True)
    response = request_json(base, '/api/load', {'model': name})
    job_id = response.get('job_id')
    if not job_id:
        print(f'[{name}] already loaded', flush=True)
        return 0.0
    t0 = time.monotonic()
    last_state = None
    while True:
        job = request_json(base, f'/api/jobs/{job_id}')
        state = job.get('state', 'unknown')
        elapsed = time.monotonic() - t0
        if state != last_state or state == 'compiling_or_loading':
            print(f'[{name}] {state} | elapsed {elapsed:.0f}s', flush=True)
            last_state = state
        if state == 'ready':
            return elapsed
        if state == 'failed':
            raise RuntimeError(f'{name} failed to load: {job.get("error")}')
        if elapsed > timeout:
            raise TimeoutError(f'{name}: loading longer than {timeout}s; check server logs')
        time.sleep(interval)


def infer(base, name, text, expected, timeout):
    start = time.perf_counter()
    response = request_json(
        base, '/v1/embeddings', {'model': name, 'input': [text], 'encoding_format': 'base64'}, timeout=timeout
    )
    elapsed = time.perf_counter() - start
    usage = response.get('usage', {}).get('total_tokens')
    if usage != expected:
        raise RuntimeError(
            f'{name}: expected {expected} input tokens, server returned {usage}; '
            'possible truncation or usage mismatch'
        )
    data = response.get('data', [])
    if len(data) != 1:
        raise RuntimeError(f'{name}: expected one embedding, got {len(data)}')
    vector = base64.b64decode(data[0]['embedding'], validate=True)
    if len(vector) != 4096:
        raise RuntimeError(f'{name}: expected 1024 FP32 dimensions, got {len(vector) // 4}')
    if not all(math.isfinite(f) for (f,) in struct.iter_unpack('<f', vector)):
        raise RuntimeError('Invalid embedding (NaN/inf)')
    return elapsed, expected


def progress(name, length, done, total, t0, inflight):
    elapsed = max(0.001, time.monotonic() - t0)
    rate = done / elapsed
    eta = f'{(total - done) / rate:.0f}s' if rate else '—'
    print(
        f'[{name} tokens={length}] {done}/{total} ({done / total:.0%}) '
        f'| {rate:.3f} texts/s | ETA {eta} | active={inflight} '
        f'| elapsed={elapsed:.0f}s',
        flush=True,
    )


def run_length(base, model, length, samples, concurrency, interval, timeout):
    started = time.monotonic()
    completed = 0
    latencies = []
    outstanding = {}
    pool = ThreadPoolExecutor(max_workers=concurrency)
    try:
        while completed < len(samples):
            while len(outstanding) < concurrency and completed + len(outstanding) < len(samples):
                idx = completed + len(outstanding)
                future = pool.submit(infer, base, model, samples[idx], length, timeout)
                outstanding[future] = idx
            done, _ = wait(outstanding, timeout=interval, return_when=FIRST_COMPLETED)
            for future in done:
                outstanding.pop(future)
                seconds, _ = future.result()
                latencies.append(seconds)
                completed += 1
            progress(model, length, completed, len(samples), started, len(outstanding))
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    elapsed = time.monotonic() - started
    return {
        'model': model,
        'context_tokens': length,
        'texts': len(samples),
        'total_tokens': length * len(samples),
        'seconds': round(elapsed, 3),
        'texts_per_second': round(len(samples) / elapsed, 4),
        'tokens_per_second': round(length * len(samples) / elapsed, 2),
        'latency_p50_ms': round(statistics.median(latencies) * 1000, 1),
        'latency_max_ms': round(max(latencies) * 1000, 1),
    }


def check_boundary(base, model, limit, sample):
    value = tokenizer_count(base, model, sample)
    if value != limit + 1:
        raise RuntimeError(f'Boundary probe expected {limit + 1} tokens, got {value}')
    try:
        request_json(
            base,
            '/v1/embeddings',
            {'model': model, 'input': [sample], 'encoding_format': 'base64'},
            timeout=30,
        )
    except RuntimeError as exc:
        if 'HTTP 400' in str(exc):
            print(f'[{model}] {limit + 1} tokens rejected (HTTP 400): PASS', flush=True)
            return True
        raise
    raise RuntimeError(f'{model}: {limit + 1} tokens were silently accepted; check truncation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8767')
    parser.add_argument(
        '--models', default='bge-m3:cls512', help='comma-separated aliases from the target server'
    )
    parser.add_argument('--lengths', default='512', help='exact token lengths, counting special tokens')
    parser.add_argument(
        '--samples',
        type=int,
        default=2,
        help='unique texts at each length, per model; use 1 if RAM is limited',
    )
    parser.add_argument(
        '--concurrency', type=int, default=1, help='use 1 for long 8192-token runs to avoid memory pressure'
    )
    parser.add_argument('--warmup-tokens', type=int, default=64)
    parser.add_argument('--startup-timeout', type=float, default=3600)
    parser.add_argument('--timeout', type=float, default=1800)
    parser.add_argument('--progress-interval', type=float, default=2)
    parser.add_argument('--json', type=Path, help='optional JSON report')
    args = parser.parse_args()
    if (
        args.samples < 1
        or not 1 <= args.concurrency <= 8
        or not 8 <= args.warmup_tokens <= 512
        or min(args.startup_timeout, args.timeout, args.progress_interval) <= 0
    ):
        parser.error('Invalid samples/concurrency/warmup/timeout')
    models = [v.strip() for v in args.models.split(',') if v.strip()]
    if not models or len(set(models)) != len(models):
        parser.error('Specify distinct models')
    try:
        lengths = sorted(set(int(x) for x in args.lengths.split(',')))
    except ValueError:
        parser.error('--lengths must contain comma-separated integers')
    if not lengths or lengths[0] < 8 or lengths[-1] > 8192:
        parser.error('Lengths must be in 8..8192')

    try:
        catalog = {m['name']: m for m in request_json(args.url, '/api/tags')['models']}
        for name in models:
            if name not in catalog:
                raise RuntimeError(f'Unknown profile {name}; check GET /api/tags')
            if not catalog[name]['available']:
                raise RuntimeError(f'Missing graph/weights for {name}: {catalog[name]["graph"]}')
        report = {
            'lengths': lengths,
            'samples_per_length': args.samples,
            'runs': [],
            'load_times_s': {},
            'boundary_checks': {},
        }
        inputs = {}
        for model in models:
            startup = load(args.url, model, args.startup_timeout, args.progress_interval)
            report['load_times_s'][model] = round(startup, 2)
            status = request_json(args.url, '/api/ps')
            limit = status.get('model_status', {}).get('max_tokens')
            if not isinstance(limit, int) or limit < 8:
                raise RuntimeError(f'No max_tokens in /api/ps for {model}')
            print(f'[{model}] max context={limit} tokens', flush=True)
            warm = construct_exact(args.url, model, args.warmup_tokens, 990001)
            start = time.monotonic()
            infer(args.url, model, warm, args.warmup_tokens, args.timeout)
            print(f'[{model}] warmup {time.monotonic() - start:.2f}s', flush=True)
            for length in lengths:
                if length > limit:
                    print(f'[{model}] {length} tokens: SKIP (context limit {limit})', flush=True)
                    continue
                if length not in inputs:
                    print(f'[{model}] building {args.samples} exact {length}-token inputs...', flush=True)
                    inputs[length] = [
                        construct_exact(args.url, model, length, i) for i in range(args.samples)
                    ]
                for text in inputs[length]:
                    observed = tokenizer_count(args.url, model, text)
                    if observed != length:
                        raise RuntimeError(
                            f'Different tokenizer counts across profiles: {observed} != {length}'
                        )
                report['runs'].append(
                    run_length(
                        args.url,
                        model,
                        length,
                        inputs[length],
                        args.concurrency,
                        args.progress_interval,
                        args.timeout,
                    )
                )
            boundary = limit + 1
            if boundary <= 8193:  # test 513 for baseline and 8193 for full context
                bad = construct_exact(args.url, model, boundary, 990002)
                report['boundary_checks'][model] = check_boundary(args.url, model, limit, bad)
        lengths_shared = set(x['context_tokens'] for x in report['runs'])
        for model in models:
            lengths_shared &= {x['context_tokens'] for x in report['runs'] if x['model'] == model}
        if len(models) >= 2:
            report['shared_speedups'] = {}
            for length in sorted(lengths_shared):
                a = next(
                    r for r in report['runs'] if r['model'] == models[0] and r['context_tokens'] == length
                )
                for other in models[1:]:
                    b = next(
                        r for r in report['runs'] if r['model'] == other and r['context_tokens'] == length
                    )
                    report['shared_speedups'][f'{models[0]} -> {other} @ {length} tokens'] = round(
                        b['tokens_per_second'] / a['tokens_per_second'], 3
                    )
        print('\n=== BGE-M3 LONG CONTEXT RESULTS ===', flush=True)
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        if args.json:
            args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        return 0
    except (RuntimeError, ValueError, KeyError, TypeError, OSError, URLError, TimeoutError) as exc:
        print('ERROR: ' + str(exc), file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print('\nInterrupted. Already submitted server requests may finish.', file=sys.stderr)
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
