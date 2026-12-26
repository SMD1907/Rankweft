"""Short end-to-end benchmark of a static long-context BGE-M3 graph."""

import argparse
import gc
import math
import os
import time
from pathlib import Path
from statistics import median

import numpy as np

from hub_runtime.bulk import model_dir
from hub_runtime.optimized import OptimizedBgeM3
from scripts.bge_pdf_chunks import chunks, pages, passages, tokenizer

from .quick_bge_pdf import PROBES, corpus_folder

QUALITY_PROBES = PROBES + [
    (
        '4219_EI',
        6,
        '1450 1650 1850',
        'Какова минимальная длина площадки поперечной станции на линии I–III категории при полезной длине путей 850 м?',
    ),
    (
        '4219_EI',
        8,
        'Схемы станций разрабатываются',
        'Какие исходные данные учитывают при разработке немасштабной схемы промежуточной станции?',
    ),
    (
        '4219_EI',
        12,
        'на горизонтальной площадке',
        'На какой площадке по общему правилу размещают промежуточную станцию и какие уклоны допускаются?',
    ),
    (
        '4219_EI',
        13,
        'на продолжении вытяжного пути',
        'К каким станционным путям целесообразно присоединить путь необщего пользования?',
    ),
    (
        '4293772463',
        8,
        'проектную линию',
        'Что на продольном профиле железнодорожного пути показывают сплошной толстой линией?',
    ),
    (
        '4293772463',
        9,
        'тангенсы',
        'Какие числовые характеристики поворотов и кривых указывают на плане путей?',
    ),
    (
        '4293772463',
        12,
        'делящих перегон на блок-участки',
        'Для каких раздельных пунктов разрешено не составлять план путевого развития?',
    ),
    ('9736', 8, 'колеи 1520 мм', 'Где в ГОСТе перечислены графические знаки путей нормальной и узкой колеи?'),
    (
        '9736',
        12,
        'Кран опробования тормозов',
        'Где искать графический знак крана для проверки тормозов и устройства пневмообдувки стрелок?',
    ),
]


def sample(tok, length, folder, stem='4219_EI'):
    pdf = folder / f'{stem}.pdf'
    text = ' '.join(body for _, body in pages(pdf, 4, 10))
    return exact_text(tok, length, text)


def exact_text(tok, length, text):
    for _, _, passage in chunks(text, tok, limit=length):
        missing = length - len(tok.encode(passage).ids)
        if missing == 0:
            return passage
        if 0 < missing <= 8:
            for word in (' и', ' тест', ' .'):
                candidate = passage + word * missing
                if len(tok.encode(candidate).ids) == length:
                    return candidate
    raise RuntimeError(f'Cannot construct a {length}-token input. Provide more text.')


def measure(engine, text, length, runs, seconds):
    before = engine.status()
    latencies = []
    started = time.perf_counter()
    notify_at = 15
    while True:
        start = time.perf_counter()
        vectors, used = engine.encode([text])
        elapsed = time.perf_counter() - start
        if used != length or len(vectors) != 1 or vectors[0].shape != (1024,):
            raise RuntimeError('Unexpected token count or embedding shape')
        latencies.append(elapsed)
        wall = time.perf_counter() - started
        if seconds:
            if wall >= notify_at:
                print(f'{len(latencies)} requests in {wall:.1f} s', flush=True)
                notify_at += 15
            if wall >= seconds:
                break
        else:
            print(
                f'npu{length} [{len(latencies)}/{runs}]: {used} tokens, {elapsed:.3f} s, '
                f'{used / elapsed:.1f} tokens/s',
                flush=True,
            )
            if len(latencies) == runs:
                break
    stats = engine.status()
    count = len(latencies)
    if stats['vectors'] - before['vectors'] != count or stats['cache_hits'] != before['cache_hits']:
        raise RuntimeError('Expected one fresh embedding per run')
    p95 = sorted(latencies)[math.ceil(count * 0.95) - 1]
    print(
        f'npu{length}: {count} requests, {wall:.2f} s, {count * length / wall:.1f} tokens/s; '
        f'p50={median(latencies) * 1000:.1f} ms, p95={p95 * 1000:.1f} ms',
        flush=True,
    )


def quality_inputs(tok, length, full_text, folder):
    stems = list(dict.fromkeys(probe[0] for probe in QUALITY_PROBES))
    candidates = []
    for stem in stems:
        group = list(pages(folder / (stem + '.pdf'), 5, 14))
        page_text = dict(group)
        for spans, part in passages(group, tok, min(length, 512)):
            evidence = {n: page_text[n][left:right] for n, left, right in spans}
            candidates.append((stem, evidence, part))
    full = [full_text] + [sample(tok, length, folder, stem) for stem in stems[1:]]
    # Same first 512 model tokens, different suffix. A silently truncating
    # backend would produce the same vector for these two inputs.
    enc = tok.encode(full_text)
    prefix_end = enc.offsets[540][1]
    altered = full_text[:prefix_end] + ' ' + full[-1]
    for _, _, part in chunks(altered, tok, limit=length):
        changed = tok.encode(part).ids
        if len(changed) >= length - 8 and changed[:512] == enc.ids[:512] and changed != enc.ids:
            full.append(part)
            break
    if len(full) != 4:
        raise RuntimeError('Could not build a matched-prefix long-context probe')
    texts = full + [q for _, _, _, q in QUALITY_PROBES] + [p[2] for p in candidates]
    return texts, candidates


def answer_ranks(queries, documents, candidates):
    ranks = []
    for (stem, page, anchor, _), row in zip(QUALITY_PROBES, queries @ documents.T, strict=True):
        matching = {
            i for i, (s, spans, _) in enumerate(candidates) if s == stem and anchor in spans.get(page, '')
        }
        if not matching:
            raise RuntimeError(f'Expected answer text missing from {stem} page {page}: {anchor}')
        ranks.append(next(rank for rank, i in enumerate(np.argsort(-row, kind='stable'), 1) if i in matching))
    return ranks


def verify_quality(npu, cpu, candidates):
    for vectors in (npu, cpu):
        if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
            raise RuntimeError('Invalid embedding values or normalization')
    cosines = np.clip(np.sum(npu * cpu, axis=1), -1, 1)
    print(
        f'CPU vs NPU cosine ({len(cosines)} vectors): full documents={cosines[:3].tolist()}, '
        f'min={min(cosines):.6f}, median={median(cosines):.6f}',
        flush=True,
    )
    cpu_delta = float(np.linalg.norm(cpu[0] - cpu[3]))
    npu_delta = float(np.linalg.norm(npu[0] - npu[3]))
    print(f'Changed suffix after token 512: vector distance CPU={cpu_delta:.6f}, NPU={npu_delta:.6f}')
    query = slice(4, 4 + len(QUALITY_PROBES))
    docs = slice(query.stop, None)
    baseline = answer_ranks(cpu[query], cpu[docs], candidates)
    accelerated = answer_ranks(npu[query], npu[docs], candidates)
    mixed = answer_ranks(npu[query], cpu[docs], candidates)
    for label, ranks in (('CPU → CPU', baseline), ('NPU → NPU', accelerated), ('NPU → CPU', mixed)):
        hits = sum(r <= 3 for r in ranks)
        mrr = sum(1 / r for r in ranks) / len(ranks)
        print(f'{label}: top-3={hits}/{len(ranks)}, MRR={mrr:.3f}, ranks={ranks}')
    lost = [q for (_, _, _, q), a, b in zip(QUALITY_PROBES, baseline, accelerated, strict=True) if a <= 3 < b]
    for question in lost:
        print(f'NPU lost CPU top-3 hit: {question}')
    if min(cosines) < 0.99 or npu_delta < max(0.001, 0.5 * cpu_delta) or lost:
        raise RuntimeError('Quality check failed: cosine, suffix sensitivity or retrieval regression')
    print('Quality check: PASS', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens', type=int, choices=(1024, 1536, 2056), default=2056)
    parser.add_argument('--runs', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--seconds', type=int, help='Measure repeated uncached requests for this duration')
    parser.add_argument('--verify', action='store_true', help='Check CPU agreement and PDF answer retrieval')
    parser.add_argument(
        '--verify-only', action='store_true', help='Skip timing and run only the quality suite'
    )
    parser.add_argument('--pdf-dir', type=Path, help='Directory with the reference PDF files')
    parser.add_argument(
        '--text-file', type=Path, help='Use your UTF-8 text for timing without the PDF corpus'
    )
    args = parser.parse_args()
    verify = args.verify or args.verify_only
    if args.text_file and (verify or args.pdf_dir):
        parser.error('--text-file only supports timing, without --pdf-dir or --verify')
    if args.seconds is not None and not 15 <= args.seconds <= 120:
        parser.error('--seconds must be between 15 and 120')
    length = args.tokens
    root = model_dir()
    graph = root / 'onnx' / f'bge-m3-b1-s{length}.onnx'
    if not graph.is_file():
        raise SystemExit(f'Missing ONNX graph: {graph}')
    os.environ['EMBEDDING_RAM_CACHE'] = '0'
    if args.text_file:
        text = exact_text(tokenizer(), length, args.text_file.read_text(encoding='utf-8'))
    else:
        folder = corpus_folder(args.pdf_dir)
        text = sample(tokenizer(), length, folder)
    start = time.perf_counter()
    engine = OptimizedBgeM3(root, 'npu', graph=graph, token_limit=length)
    try:
        if (engine.static_batch, engine.static_seq) != (1, length):
            raise RuntimeError(f'Expected static shape [1,{length}]')
        print(f'Load and NPU warmup: {time.perf_counter() - start:.2f} s', flush=True)
        if args.seconds and not args.verify_only:
            engine.encode([text])  # Prime full-length inference before starting the clock.
        ready = os.getenv('RAGCTL_BENCH_READY')
        if not args.verify_only:
            if ready:
                Path(ready).write_text('measure ' + str((args.seconds or 0) + 45))
            measure(engine, text, length, args.runs, args.seconds)
        if verify:
            if ready:
                Path(ready).write_text('verify 300')
            texts, candidates = quality_inputs(tokenizer(), length, text, folder)
            npu = np.stack(engine.encode(texts)[0])
    finally:
        engine.close()
    if verify:
        del engine
        gc.collect()
        os.environ.setdefault('EMBEDDING_CPU_THREADS', '4')
        os.environ['EMBEDDING_BATCH_SIZE'] = '1'
        reference = OptimizedBgeM3(root, 'cpu', token_limit=length)
        try:
            cpu = np.stack(reference.encode(texts)[0])
            verify_quality(npu, cpu, candidates)
        finally:
            reference.close()


if __name__ == '__main__':
    main()
