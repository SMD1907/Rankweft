#!/usr/bin/env python3
"""Бенчмарк BGE reranker через работающий NPU HTTP-сервер (без сравнения с CPU).

Совместим с Rankweft: POST /v1/rerank, модель BAAI/bge-reranker-v2-m3.
Не загружает ONNX-файлы напрямую и не требует сторонних Python-пакетов.

Запуск сервера из каталога проекта:
    NPU_SERVICE=rerank ./rankweft standalone

Бенчмарк (из корня проекта):
    python3 -m benchmarks.bench_reranker
    python3 -m benchmarks.bench_reranker --total 2048 --batch 32 --concurrency 2 --words 60

Результат: latency p50/p95/p99 запросов, пары/с, запросы/с, общая длительность.
На стороне сервера каждый уникальный документ запроса соответствует одному reranker NPU inference.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

MODEL = 'BAAI/bge-reranker-v2-m3'
WORDS = (
    'система данные обработка документа поиск результат запрос индекс модель качество '
    'релевантность скорость память ускоритель технология оптимизация обслуживание '
    'параметр распределение задача вычисление информация документирование контекст '
    'алгоритм инструкция значение анализ проверка функция пользователь интерфейс '
    'фрагмент система пакет сервер соединение очередь время ответ точность код '
    'структура требование описание поток данные доступ хранение содержимое'
).split()


def percentile(values: list[float], p: float) -> float:
    """Linear interpolation, compatible with common pXX metrics."""
    if not values:
        raise ValueError('Empty sample')
    values = sorted(values)
    at = (len(values) - 1) * p / 100.0
    left = int(at)
    right = min(left + 1, len(values) - 1)
    return values[left] + (values[right] - values[left]) * (at - left)


def get_json(url: str, timeout: float) -> dict:
    req = Request(url, headers={'Accept': 'application/json'})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def ensure_npu(url: str, timeout: float) -> None:
    parsed = urlsplit(url)
    health_url = urlunsplit((parsed.scheme, parsed.netloc, '/health', '', ''))
    info = get_json(health_url, timeout)
    # Accept old systemd server health format and newer combined-model format.
    reranker = info.get('reranker', info)
    if not isinstance(reranker, dict):
        raise RuntimeError(f'В ответе {health_url} нет статуса reranker')
    providers = reranker.get('providers', [])
    if (
        reranker.get('loaded', True) is not True
        or reranker.get('npu_assigned') is not True
        or 'VitisAIExecutionProvider' not in providers
    ):
        raise RuntimeError(
            'NPU-ранкер не подтверждён через /health: ' + json.dumps(reranker, ensure_ascii=False)
        )
    if reranker.get('model') != MODEL:
        raise RuntimeError(f'Сервер использует другую модель: {reranker.get("model")!r}')


def make_document(number: int, word_count: int, seed: int) -> str:
    # Уникальный идентификатор исключает внутреннюю дедупликацию документов.
    rng = random.Random((seed + 1) * 1000000007 + number)
    body = ' '.join(rng.choices(WORDS, k=word_count))
    return f'Документ #{number}. {body}.'


def post_rerank(url: str, query: str, documents: list[str], timeout: float) -> float:
    payload = json.dumps(
        {'model': MODEL, 'query': query, 'documents': documents}, ensure_ascii=False, separators=(',', ':')
    ).encode('utf-8')
    req = Request(
        url, data=payload, headers={'Content-Type': 'application/json; charset=utf-8'}, method='POST'
    )
    begin = time.perf_counter()
    with urlopen(req, timeout=timeout) as response:
        result = json.load(response)
    elapsed_ms = (time.perf_counter() - begin) * 1000.0
    if not isinstance(result, dict) or result.get('model') != MODEL:
        raise RuntimeError('В ответе отсутствует ожидаемое имя модели')
    items = result.get('results')
    if not isinstance(items, list) or len(items) != len(documents):
        raise RuntimeError(
            f'Ожидалось {len(documents)} результатов, получено '
            f'{len(items) if isinstance(items, list) else "не список"}'
        )
    if sorted(item.get('index') for item in items) != list(range(len(documents))):
        raise RuntimeError('Некорректные индексы результатов rerank')
    for item in items:
        score = item.get('relevance_score')
        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
            or not 0.0 <= score <= 1.0
        ):
            raise RuntimeError(f'Некорректный relevance_score: {score!r}')
    return elapsed_ms


def run(args: argparse.Namespace) -> None:
    ensure_npu(args.url, args.timeout)
    print(f'NPU reranker: {MODEL} | VitisAIExecutionProvider подтверждён', flush=True)
    print(f'Прогрев: {args.warmup} запрос(а/ов) по {args.batch} документов', flush=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i in range(args.warmup):
            documents = [
                make_document(-1000000 - i * args.batch - j, args.words, args.seed) for j in range(args.batch)
            ]
            future = pool.submit(post_rerank, args.url, args.query, documents, args.timeout)
            waiting_since = time.perf_counter()
            while not future.done():
                wait([future], timeout=args.progress_interval)
                if not future.done():
                    print(
                        f'[NPU reranker] прогрев {i + 1}/{args.warmup}: '
                        f'{time.perf_counter() - waiting_since:.0f}с...',
                        flush=True,
                    )
            print(f'[NPU reranker] прогрев {i + 1}/{args.warmup}: {future.result():.1f} мс', flush=True)

    latencies: list[float] = []
    processed = 0
    requests = 0
    in_flight = set()
    start = time.perf_counter()
    last_report = 0.0

    def progress(force=False):
        nonlocal last_report
        now = time.perf_counter()
        if not force and now - last_report < args.progress_interval:
            return
        last_report = now
        elapsed = max(now - start, 0.001)
        speed = processed / elapsed
        eta = f'{(args.total - processed) / speed:.0f}с' if speed else '—'
        print(
            f'[NPU reranker] {processed}/{args.total} ({processed / args.total:.0%}) '
            f'| {speed:.2f} пар/с | ETA {eta} | в работе {len(in_flight)} '
            f'| прошло {elapsed:.0f}с',
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        try:
            for offset in range(0, args.total, args.batch):
                count = min(args.batch, args.total - offset)
                documents = [make_document(offset + i, args.words, args.seed) for i in range(count)]
                future = pool.submit(
                    lambda docs=documents: (post_rerank(args.url, args.query, docs, args.timeout), len(docs))
                )
                in_flight.add(future)
                requests += 1
                while len(in_flight) >= 2 * args.concurrency:
                    done, in_flight = wait(
                        in_flight, timeout=args.progress_interval, return_when=FIRST_COMPLETED
                    )
                    for finished in done:
                        latency, count_done = finished.result()
                        latencies.append(latency)
                        processed += count_done
                    progress()
            # Дождаться всех задач, не исключая оставшиеся запросы из замера.
            while in_flight:
                done, in_flight = wait(in_flight, timeout=args.progress_interval, return_when=FIRST_COMPLETED)
                for finished in done:
                    latency, count_done = finished.result()
                    latencies.append(latency)
                    processed += count_done
                progress()
        except Exception:
            for future in in_flight:
                future.cancel()
            raise

    elapsed = time.perf_counter() - start
    progress(force=True)
    print('\n=== Результат NPU reranker ===')
    print(f'Модель:               {MODEL}')
    print(f'Документов (пар):     {processed:,}')
    print(f'HTTP-запросов:        {requests:,}')
    print(f'Размер запроса:       {args.batch} (последний может быть меньше)')
    print(f'Одновременных HTTP:   {args.concurrency}')
    print(f'Слов на документ:     {args.words} (ONNX ограничивает пару 128 токенами)')
    print(f'Общее время:          {elapsed:.3f} с')
    print(f'Пропускная способность: {processed / elapsed:.2f} пар/с')
    print(f'HTTP-пропускная способность: {requests / elapsed:.2f} запросов/с')
    print(
        f'Задержка запроса:     p50={statistics.median(latencies):.2f} мс  '
        f'p95={percentile(latencies, 95):.2f} мс  '
        f'p99={percentile(latencies, 99):.2f} мс  '
        f'макс={max(latencies):.2f} мс'
    )
    print('Примечание: измеряется полный HTTP-путь (включая токенизацию и NPU).')


def main() -> int:
    parser = argparse.ArgumentParser(description='HTTP-бенчмарк только NPU BGE reranker')
    parser.add_argument(
        '--url',
        default='http://127.0.0.1:8765/v1/rerank',
        help='Адрес /v1/rerank (по умолчанию локальный сервер)',
    )
    parser.add_argument(
        '--total', type=int, default=512, help='Количество уникальных документов в основном замере (512)'
    )
    parser.add_argument('--batch', type=int, default=16, help='Документов в HTTP-запросе: 1..256 (16)')
    parser.add_argument(
        '--concurrency', type=int, default=1, help='Количество одновременных HTTP-запросов (1)'
    )
    parser.add_argument(
        '--warmup', type=int, default=2, help='Запросов на прогрев, не учитываются в статистике (2)'
    )
    parser.add_argument('--words', type=int, default=60, help='Примерное количество слов в документе (60)')
    parser.add_argument('--seed', type=int, default=42, help='Seed генератора документов (42)')
    parser.add_argument(
        '--query', default='Как оптимизировать поиск по большим документам?', help='Текст поискового запроса'
    )
    parser.add_argument(
        '--timeout', type=float, default=600.0, help='Таймаут одного HTTP-запроса в секундах (600)'
    )
    parser.add_argument(
        '--progress-interval', type=float, default=1.0, help='Выводить прогресс каждые N секунд (1)'
    )
    args = parser.parse_args()
    if args.total < 1 or not 1 <= args.batch <= 256 or args.concurrency < 1:
        parser.error('--total >= 1, --batch 1..256, --concurrency >= 1')
    if args.warmup < 0 or args.words < 1 or args.timeout <= 0 or args.progress_interval <= 0:
        parser.error('--warmup >= 0, --words >= 1, --timeout > 0, --progress-interval > 0')
    if not 1 <= len(args.query) <= 4096:
        parser.error('--query должен содержать от 1 до 4096 символов')
    parsed = urlsplit(args.url)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        parser.error('--url должен быть HTTP(S)-адресом')

    try:
        run(args)
    except HTTPError as exc:
        detail = exc.read(500).decode('utf-8', errors='replace')
        print(f'ОШИБКА: HTTP {exc.code} {exc.reason}: {detail}', file=sys.stderr)
        return 1
    except (URLError, OSError, RuntimeError, ValueError) as exc:
        print(f'ОШИБКА: {exc}', file=sys.stderr)
        print('Проверьте запуск: NPU_SERVICE=rerank ./rankweft standalone', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
