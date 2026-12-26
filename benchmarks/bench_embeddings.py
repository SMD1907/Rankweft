#!/usr/bin/env python3
"""HTTP benchmark for BGE-M3, without external Python dependencies.

Start a dedicated server (old systemd reranker can keep using port 8765):
    NPU_SERVICE=embeddings EMBEDDING_BACKEND=cpu ./run-npu-server
    python3 -m benchmarks.bench_embeddings --total 1024 --batch 32 --concurrency 4

Measures full HTTP+tokenization+inference path. Uses distinct chunks to avoid
server-side embedding cache. CPU/NPU speed must be measured on actual hardware.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

MODEL = 'BAAI/bge-m3'


def health_check(url, timeout, *, allow_cold=False):
    parts = urlsplit(url)
    if parts.scheme not in ('http', 'https') or not parts.netloc:
        raise ValueError('--url must be an http(s) URL')
    health_url = urlunsplit((parts.scheme, parts.netloc, '/v1/embeddings/health', '', ''))
    try:
        with urlopen(
            Request(health_url, headers={'Accept': 'application/json'}), timeout=timeout
        ) as response:
            info = json.load(response)
    except HTTPError as error:
        if error.code == 404:
            raise RuntimeError(
                f'{health_url} returned 404. This is not the BGE-M3 embeddings server. '
                'Your old systemd reranker may be listening on port 8765. '
                'Start embeddings separately: NPU_SERVICE=embeddings ./run-npu-server '
                'and benchmark port 8766.'
            ) from error
        if error.code == 503:
            if allow_cold:
                with error:
                    try:
                        status = json.load(error)
                    except (ValueError, UnicodeError):
                        status = None
                if (
                    isinstance(status, dict)
                    and 'loaded' in status
                    and status.get('state') in ('idle', 'loading')
                ):
                    return status
            raise RuntimeError(f'BGE-M3 is not loaded at {health_url}; check server logs.') from error
        raise
    if info.get('model') != MODEL or info.get('dimensions') != 1024:
        raise RuntimeError(f'{health_url}: wrong model/response: {info!r}')
    return info


def post(url, items, timeout, *, require_remote=False):
    payload = json.dumps(
        {'model': MODEL, 'input': items, 'encoding_format': 'base64'}, ensure_ascii=False
    ).encode('utf-8')
    request = Request(url, data=payload, headers={'Content-Type': 'application/json'}, method='POST')
    begin = time.perf_counter()
    try:
        with urlopen(request, timeout=timeout) as response:
            location = response.headers.get('X-Embedding-Location')
            if require_remote and location != 'remote':
                raise RuntimeError(
                    f'Embedding route changed to {location or "unknown"}; no PC throughput reported'
                )
            data = json.load(response)
    except HTTPError as error:
        detail = error.read(500).decode('utf-8', errors='replace')
        raise RuntimeError(f'HTTP {error.code} from embeddings server: {detail}') from error
    elapsed = time.perf_counter() - begin
    if data.get('model') != MODEL or len(data.get('data', [])) != len(items):
        raise RuntimeError('Unexpected embedding response (model or vector count)')
    for item in data['data']:
        if not isinstance(item.get('embedding'), str):
            raise RuntimeError('Expected base64 embedding; check server encoding_format')
    return elapsed, int(data['usage']['total_tokens'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8766/v1/embeddings')
    parser.add_argument('--total', type=int, default=256, help='Number of unique input chunks')
    parser.add_argument('--batch', type=int, default=16, help='Chunks per HTTP request')
    parser.add_argument('--concurrency', type=int, default=4, help='Concurrent HTTP requests')
    parser.add_argument('--words', type=int, default=180, help='Approximate words in each chunk')
    parser.add_argument('--warmup', type=int, default=1, help='Warm-up HTTP requests, excluded from stats')
    parser.add_argument(
        '--require-remote', action='store_true', help='benchmark only the remote PC through Model Hub'
    )
    parser.add_argument('--timeout', type=float, default=600.0)
    parser.add_argument('--progress-interval', type=float, default=1.0, help='Live status every N seconds')
    args = parser.parse_args()
    if (
        min(args.total, args.batch, args.concurrency, args.words) <= 0
        or args.warmup < 0
        or args.timeout <= 0
        or args.progress_interval <= 0
    ):
        parser.error('counts must be positive; warmup >= 0 and timeout > 0')
    try:
        info = health_check(args.url, args.timeout, allow_cold=True)
        if args.require_remote and info.get('location') != 'remote':
            route = info.get('embedding_route') or {}
            reason = (
                route.get('last_error') or route.get('state') or info.get('location') or 'no remote route'
            )
            raise RuntimeError(f'PC route unavailable: {reason}. Check embedding_route in /api/status.')
        cold = info.get('state') in ('idle', 'loading')
        warmup = max(1, args.warmup) if cold else args.warmup
        print(
            f'BGE-M3 {"cold" if cold else "ready"}: backend={info.get("backend")} '
            f'providers={info.get("providers")} location={info.get("location")} '
            f'precision={info.get("precision")}',
            flush=True,
        )
        # Distinct IDs avoid the in-memory cache; repeated ordinary words still
        # give a reproducible workload across runs.
        text = 'This section describes a distinct feature and its dependencies. '

        def chunk(i):
            return f'Document fragment {i:08d}: ' + (text * math.ceil(args.words / 10))[: args.words * 9]

        # Warm-up heartbeat while an ONNX call is still in flight.
        with ThreadPoolExecutor(max_workers=1) as pool:
            for n in range(warmup):
                texts = [chunk(-1000 - n * args.batch - i) for i in range(args.batch)]
                future = pool.submit(post, args.url, texts, args.timeout, require_remote=args.require_remote)
                begun = time.perf_counter()
                print(f'[BGE-M3] warmup {n + 1}/{warmup}: started', flush=True)
                while not future.done():
                    wait([future], timeout=args.progress_interval)
                    if not future.done():
                        print(
                            f'[BGE-M3] warmup {n + 1}/{warmup}: '
                            f'{time.perf_counter() - begun:.0f}s elapsed...',
                            flush=True,
                        )
                elapsed, _ = future.result()
                print(f'[BGE-M3] warmup {n + 1}/{warmup}: {elapsed * 1000:.0f} ms', flush=True)
        start = time.perf_counter()
        latencies = []
        tokens = processed = requests = 0
        next_start = 0
        last_progress = 0.0
        pending = {}
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            while next_start < args.total or pending:
                while next_start < args.total and len(pending) < 2 * args.concurrency:
                    end = min(args.total, next_start + args.batch)
                    group = [chunk(i) for i in range(next_start, end)]
                    future = pool.submit(
                        post, args.url, group, args.timeout, require_remote=args.require_remote
                    )
                    pending[future] = len(group)
                    next_start = end
                    requests += 1
                done, _ = wait(pending, timeout=args.progress_interval, return_when=FIRST_COMPLETED)
                for future in done:
                    count = pending.pop(future)
                    elapsed, used = future.result()
                    latencies.append(elapsed * 1000)
                    tokens += used
                    processed += count
                now = time.perf_counter()
                if now - last_progress >= args.progress_interval or processed == args.total:
                    last_progress = now
                    age = max(now - start, 0.001)
                    speed = processed / age
                    eta = f'{(args.total - processed) / speed:.0f}s' if speed else '—'
                    print(
                        f'[BGE-M3] {processed}/{args.total} ({processed / args.total:.0%}) '
                        f'| {speed:.1f} texts/s | ETA {eta} | inflight={len(pending)} '
                        f'| elapsed={age:.0f}s',
                        flush=True,
                    )
        wall = time.perf_counter() - start
    except (RuntimeError, URLError, HTTPError, OSError, ValueError, KeyError, TypeError) as error:
        print(f'Benchmark failed: {error}', file=sys.stderr)
        return 1
    latencies.sort()

    def percentile(p):
        return latencies[min(len(latencies) - 1, math.ceil(len(latencies) * p / 100) - 1)]

    print(
        f'chunks={args.total} requests={requests} concurrency={args.concurrency} '
        f'batch={args.batch} words={args.words}'
    )
    print(f'elapsed={wall:.3f}s chunks/sec={args.total / wall:.2f} tokens/sec={tokens / wall:.1f}')
    print(
        f'HTTP request latency ms: p50={statistics.median(latencies):.1f} '
        f'p95={percentile(95):.1f} p99={percentile(99):.1f} max={max(latencies):.1f}'
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
