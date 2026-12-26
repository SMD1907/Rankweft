#!/usr/bin/env python3
"""Compare this BGE-M3 embedding HTTP server with Ollama bge-m3, not PyTorch.

Two independent, sequential runs over IDENTICAL unique text chunks. Uses only
Python standard library and prints progress/ETA while requests are pending.

Example:
    python3 -m benchmarks.bench_embeddings_vs_ollama --total 1024 --batch 32 --concurrency 4
    python3 -m benchmarks.bench_embeddings_vs_ollama --total 1024 --batch 16 --concurrency 2 \
        --server-url http://127.0.0.1:8766/v1/embeddings \
        --ollama-url http://127.0.0.1:11434/api/embed --ollama-model bge-m3

Uses fixed length, a unique nonce per invocation and identical strings for both
backends. This reduces cache contamination; tokens/sec between different
model runtimes/tokenizers are not necessarily comparable.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import random
import statistics
import struct
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen
from uuid import uuid4

LOCAL_MODEL = 'BAAI/bge-m3'
DIMENSIONS = 1024
WORDS = (
    'документ раздел таблица требования проект архитектура контекст текст анализ '
    'поиск индексация модель семантический релевантность инженерия разработка '
    'пользователь обработка скорость вычисление результат алгоритм сервис сервер '
    'обеспечение технология информация пакет оптимизация данные система метод '
    'извлечение функция компонент качество структура запрос параметры поддержка '
    'процесс интерфейс производительность память преобразование вычислитель '
    'практический пример описание руководство сложность исследование исходный '
    'обсуждение реализация частота нагрузка сеть хранилище результаты скорость '
    'проверка безопасность точность документирование задача параллельный'
).split()


def base_url_with_path(url: str, path: str) -> str:
    parsed = urlsplit(url)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        raise ValueError(f'Некорректный HTTP(S) URL: {url}')
    return urlunsplit((parsed.scheme, parsed.netloc, path, '', ''))


def fetch_json(url: str, timeout: float, payload: dict | None = None) -> dict:
    data = (
        None
        if payload is None
        else json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    )
    req = Request(
        url,
        data=data,
        method='POST' if data is not None else 'GET',
        headers={'Accept': 'application/json', 'Content-Type': 'application/json; charset=utf-8'},
    )
    try:
        with urlopen(req, timeout=timeout) as response:
            value = json.load(response)
    except HTTPError as exc:
        message = exc.read(800).decode('utf-8', errors='replace')
        raise RuntimeError(f'{url}: HTTP {exc.code}; {message}') from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f'{url}: соединение не удалось: {exc}') from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f'{url}: сервер не вернул JSON') from exc
    if not isinstance(value, dict):
        raise RuntimeError(f'{url}: ожидался JSON-объект')
    return value


def check_local(url: str, timeout: float) -> dict:
    health = base_url_with_path(url, '/v1/embeddings/health')
    try:
        info = fetch_json(health, timeout)
    except RuntimeError as exc:
        if 'HTTP 404' in str(exc):
            raise RuntimeError(
                f'{health}: это не BGE-M3 сервер. Возможно, запрос попал '
                'в старый systemd-ранкер (8765). Сервер BGE-M3 слушает 8766.'
            ) from exc
        raise
    if info.get('model') != LOCAL_MODEL or info.get('dimensions') != DIMENSIONS:
        raise RuntimeError(f'{health}: неверная модель или размерность: {info}')
    return info


def check_ollama(url: str, model: str, timeout: float) -> None:
    tags = base_url_with_path(url, '/api/tags')
    response = fetch_json(tags, timeout)
    available = [m.get('name') or m.get('model') for m in response.get('models', []) if isinstance(m, dict)]
    name = model if ':' in model else model + ':latest'
    if name not in available and model not in available:
        raise RuntimeError(
            f'Ollama не содержит модели {model!r}. Доступны: {available}. Загрузите её: ollama pull {model}'
        )


def make_chunk(index: int, nwords: int, seed: int, nonce: str) -> str:
    """Identical input on both servers; unique within run even on repeats."""
    rng = random.Random(seed + index * 1000003)
    words = rng.choices(WORDS, k=nwords)
    return f'Фрагмент {nonce}-{index:08d}. ' + ' '.join(words) + '.'


def send_batch(backend: str, url: str, model: str, texts: list[str], timeout: float) -> tuple[float, int]:
    if backend == 'server':
        payload = {'model': LOCAL_MODEL, 'input': texts, 'encoding_format': 'base64'}
    else:
        payload = {'model': model, 'input': texts, 'truncate': False, 'keep_alive': '30m'}
    t0 = time.perf_counter()
    response = fetch_json(url, timeout, payload)
    ms = (time.perf_counter() - t0) * 1000
    if backend == 'server':
        data = response.get('data')
        if response.get('model') != LOCAL_MODEL or not isinstance(data, list) or len(data) != len(texts):
            raise RuntimeError(f'{url}: неверное количество embeddings / имя модели')
        for item in data:
            if not isinstance(item, dict) or not isinstance(item.get('embedding'), str):
                raise RuntimeError(f'{url}: ожидался base64 embedding')
        tokens = response.get('usage', {}).get('total_tokens', 0)
    else:
        data = response.get('embeddings')
        if not isinstance(data, list) or len(data) != len(texts):
            raise RuntimeError(f'{url}: неверное количество embeddings')
        for item in data:
            if not isinstance(item, list) or len(item) != DIMENSIONS:
                raise RuntimeError(f'{url}: ожидались векторы размерности {DIMENSIONS}')
        tokens = response.get('prompt_eval_count', 0)
    return ms, tokens if isinstance(tokens, int) else 0


class Progress:
    def __init__(self, label: str, total: int, interval: float):
        self.label, self.total, self.interval = label, total, interval
        self.started = time.perf_counter()
        self.last_report = 0.0
        self.tty = sys.stderr.isatty()
        self.previous_width = 0

    def update(self, count: int, pending: int, *, force=False) -> None:
        now = time.perf_counter()
        if not force and now - self.last_report < self.interval:
            return
        self.last_report = now
        elapsed = max(0.001, now - self.started)
        rate = count / elapsed
        eta = f'{(self.total - count) / rate:.0f}с' if rate > 0 else '—'
        text = (
            f'[{self.label}] {count}/{self.total} ({count / self.total:.0%}) '
            f'| {rate:.1f} текстов/с | ETA {eta} '
            f'| в работе {pending} | прошло {elapsed:.0f}с'
        )
        if self.tty:
            print(
                '\r' + text.ljust(self.previous_width), end='\n' if force else '', file=sys.stderr, flush=True
            )
            self.previous_width = max(self.previous_width, len(text))
        else:
            print(text, file=sys.stderr, flush=True)


def warmup(label: str, backend: str, url: str, model: str, args, seed: int, nonce: str) -> None:
    if args.warmup == 0:
        print(f'[{label}] прогрев отключён', flush=True)
        return
    print(f'[{label}] прогрев: {args.warmup} запрос(ов) по {args.batch} текстов', flush=True)
    # Heartbeat even while a single long Ollama model loading request is running.
    with ThreadPoolExecutor(max_workers=1) as executor:
        for i in range(args.warmup):
            texts = [
                make_chunk(-10000 - i * args.batch - j, args.words, seed, nonce) for j in range(args.batch)
            ]
            future = executor.submit(send_batch, backend, url, model, texts, args.timeout)
            t0 = time.perf_counter()
            while True:
                done, _ = wait({future}, timeout=args.progress_interval)
                if done:
                    ms, _ = future.result()
                    print(f'[{label}] прогрев {i + 1}/{args.warmup}: {ms:.0f} мс', flush=True)
                    break
                print(
                    f'[{label}] прогрев {i + 1}/{args.warmup} выполняется '
                    f'({time.perf_counter() - t0:.0f}с)...',
                    file=sys.stderr,
                    flush=True,
                )


@dataclass
class Metrics:
    label: str
    total: int
    requests: int
    duration: float
    latencies: list[float]
    tokens: int

    @property
    def throughput(self) -> float:
        return self.total / self.duration

    @property
    def request_rate(self) -> float:
        return self.requests / self.duration


def benchmark(label: str, backend: str, url: str, model: str, args, seed: int, nonce: str) -> Metrics:
    print(
        f'\n[{label}] основной замер: {args.total} текстов, batch={args.batch}, '
        f'concurrency={args.concurrency}',
        flush=True,
    )
    processed = requests = tokens = 0
    latencies = []
    cursor = 0
    in_flight = {}
    progress = Progress(label, args.total, args.progress_interval)
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        while cursor < args.total or in_flight:
            while cursor < args.total and len(in_flight) < args.concurrency * 2:
                end = min(cursor + args.batch, args.total)
                texts = [make_chunk(i, args.words, seed, nonce) for i in range(cursor, end)]
                future = executor.submit(send_batch, backend, url, model, texts, args.timeout)
                in_flight[future] = len(texts)
                cursor = end
                requests += 1
            done, _ = wait(in_flight, timeout=args.progress_interval, return_when=FIRST_COMPLETED)
            for future in done:
                count = in_flight.pop(future)
                ms, used = future.result()
                processed += count
                tokens += used
                latencies.append(ms)
            progress.update(processed, len(in_flight), force=(processed == args.total))
    duration = time.perf_counter() - progress.started
    return Metrics(label, processed, requests, duration, latencies, tokens)


def percentile(values: list[float], percentile_value: float) -> float:
    values = sorted(values)
    at = (len(values) - 1) * (percentile_value / 100)
    lo = int(at)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (at - lo)


def cosine_check(server_url: str, ollama_url: str, ollama_model: str, timeout: float):
    text = 'Как оптимизировать семантический поиск по очень большим документам?'
    first = fetch_json(
        server_url, timeout, {'model': LOCAL_MODEL, 'input': [text], 'encoding_format': 'base64'}
    )
    second = fetch_json(
        ollama_url, timeout, {'model': ollama_model, 'input': [text], 'truncate': False, 'keep_alive': '30m'}
    )
    raw = base64.b64decode(first['data'][0]['embedding'], validate=True)
    if len(raw) != DIMENSIONS * 4:
        raise RuntimeError(f'BGE-M3 сервер вернул {len(raw)} байт, ожидалось {DIMENSIONS * 4}')
    a = struct.unpack('<' + 'f' * DIMENSIONS, raw)
    b = second['embeddings'][0]
    if len(b) != DIMENSIONS:
        raise RuntimeError('Ollama вернула embedding неправильной размерности')
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        raise RuntimeError('Нулевой вектор: нельзя вычислить cosine')
    return dot / (norm_a * norm_b)


def print_metrics(m: Metrics) -> None:
    print(
        f'\n{m.label}: {m.total} текстов за {m.duration:.2f} с '
        f'| {m.throughput:.2f} текстов/с | {m.request_rate:.2f} запросов/с'
    )
    print(
        f'    HTTP latency: p50={statistics.median(m.latencies):.1f} мс '
        f'p95={percentile(m.latencies, 95):.1f} мс '
        f'p99={percentile(m.latencies, 99):.1f} мс '
        f'max={max(m.latencies):.1f} мс'
    )
    if m.tokens:
        print(f'    Токенов по отчёту сервера: {m.tokens} ({m.tokens / m.duration:.0f}/с)')


def run(args):
    print('Проверяю серверы...', flush=True)
    info = check_local(args.server_url, args.timeout)
    print(
        f'BGE-M3 сервер: {args.server_url} | backend={info.get("backend")} '
        f'| providers={info.get("providers")}',
        flush=True,
    )
    check_ollama(args.ollama_url, args.ollama_model, args.timeout)
    print(f'Ollama: {args.ollama_url} | модель={args.ollama_model}', flush=True)
    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(1, 2**63)
    nonce = uuid4().hex[:12]
    print(
        f'Набор: {args.total} одинаковых для обоих серверов текстов по ~{args.words} слов. '
        'Замеры последовательные (без конкуренции за ресурсы).',
        flush=True,
    )
    configs = {
        'server': ('Наш сервер', 'server', args.server_url, LOCAL_MODEL),
        'ollama': ('Ollama', 'ollama', args.ollama_url, args.ollama_model),
    }
    order = ['server', 'ollama'] if args.order == 'server-first' else ['ollama', 'server']
    results = {}
    for key in order:
        label, backend, url, model = configs[key]
        warmup(label, backend, url, model, args, seed, nonce)
        results[key] = benchmark(label, backend, url, model, args, seed, nonce)
    print('\n' + '=' * 68)
    print('BGE-M3: наш embedding-сервер vs Ollama (только HTTP, без PyTorch)')
    print('=' * 68)
    print_metrics(results['server'])
    print_metrics(results['ollama'])
    fast = max(results['server'].throughput, results['ollama'].throughput)
    slow = min(results['server'].throughput, results['ollama'].throughput)
    winner = 'Наш сервер' if results['server'].throughput > results['ollama'].throughput else 'Ollama'
    if math.isclose(fast, slow, rel_tol=0.001):
        print('\nИТОГ: практически одинаковая скорость.')
    else:
        print(f'\nИТОГ: {winner} быстрее в {fast / slow:.2f}x по текстам/с.')
    if args.cosine:
        print('Проверяю cosine на одном одинаковом тексте (вне замеров)...', flush=True)
        print(
            f'Cosine similarity: {cosine_check(args.server_url, args.ollama_url, args.ollama_model, args.timeout):.6f}'
        )
    print(
        'Примечание: сравнение включает HTTP, токенизацию и инференс; '
        'разные форматы/квантование моделей могут влиять на качество и скорость.'
    )


def main() -> int:
    p = argparse.ArgumentParser(description='Сравнение BGE-M3: локальный сервер vs Ollama с прогрессом')
    p.add_argument('--server-url', default='http://127.0.0.1:8766/v1/embeddings')
    p.add_argument('--ollama-url', default='http://127.0.0.1:11434/api/embed')
    p.add_argument('--ollama-model', default='bge-m3')
    p.add_argument('--total', type=int, default=1024, help='Количество фрагментов (1024)')
    p.add_argument('--batch', type=int, default=16, help='Текстов в HTTP-запросе (16)')
    p.add_argument('--concurrency', type=int, default=4, help='Параллельные запросы (4)')
    p.add_argument('--words', type=int, default=180, help='Слов на текст (180)')
    p.add_argument('--warmup', type=int, default=1, help='Прогревочных запросов к каждому серверу (1)')
    p.add_argument('--timeout', type=float, default=600, help='Таймаут одного запроса, сек (600)')
    p.add_argument('--progress-interval', type=float, default=1.0, help='Прогресс каждые N секунд (1)')
    p.add_argument('--order', choices=['server-first', 'ollama-first'], default='server-first')
    p.add_argument('--seed', type=int, default=None, help='Seed набора данных (по умолчанию случайный)')
    p.add_argument(
        '--cosine', action='store_true', help='Дополнительно проверить cosine similarity векторов вне замера'
    )
    args = p.parse_args()
    if args.total <= 0 or args.batch <= 0 or args.concurrency <= 0 or args.words <= 0:
        p.error('--total, --batch, --concurrency, --words должны быть > 0')
    if args.warmup < 0 or args.timeout <= 0 or args.progress_interval <= 0:
        p.error('--warmup >= 0; --timeout и --progress-interval > 0')
    try:
        base_url_with_path(args.server_url, '/health')
        base_url_with_path(args.ollama_url, '/api/tags')
        run(args)
    except (RuntimeError, OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        print(f'ОШИБКА: {exc}', file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print('\nПрервано пользователем.', file=sys.stderr)
        return 130
    return 0


if __name__ == '__main__':
    sys.exit(main())
