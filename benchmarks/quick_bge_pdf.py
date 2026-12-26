"""Paired BGE-M3 benchmark on the same source pages, with retrieval checks."""

import argparse
import time
from pathlib import Path

import numpy as np

from hub_runtime.bulk import ROOT, model_dir, save_json
from hub_runtime.embedding_manager import EmbeddingHub
from scripts.bge_pdf_chunks import pages, passages, tokenizer

# Answer spans on numbered PDF pages (physical page numbers).
PROBES = [
    (
        '4219_EI',
        7,
        'станцию поперечного типа',
        'Какой тип станции помещается на площадке длиной 2500 метров?',
    ),
    ('4293772463', 7, 'таблице 1', 'Где в ГОСТе перечислены рекомендуемые масштабы чертежей марки ПЖ?'),
    (
        '9736',
        5,
        'ГОСТ 2.749',
        'Какой стандарт определяет обозначения железнодорожной сигнализации и блокировки?',
    ),
]


def corpus_folder(folder=None):
    if folder is None:
        folder = ROOT / 'benchmarks' / 'corpus'
        legacy = ROOT.parent / 'ragctl' / 'tests_data'
        if not folder.exists() and legacy.is_dir():
            folder = legacy
    missing = [stem + '.pdf' for stem, *_ in PROBES if not (folder / (stem + '.pdf')).is_file()]
    if missing:
        raise SystemExit(f'Missing PDFs in {folder}: {", ".join(missing)}. Supply --pdf-dir.')
    return folder


def run(engine, folder, limits):
    tok = tokenizer()
    corpus = [
        (stem, number, body)
        for stem, _, _, _ in PROBES
        for number, body in pages(folder / (stem + '.pdf'), 5, 8)
        if body
    ]
    source_tokens = sum(len(tok.encode(body, add_special_tokens=False).ids) for _, _, body in corpus)
    query_vectors, _ = engine.encode([q for _, _, _, q in PROBES])
    results = []
    for limit in limits:
        candidates = []
        for stem, _, _, _ in PROBES:
            group = [(n, t) for s, n, t in corpus if s == stem]
            page_text = dict(group)
            for spans, part in passages(group, tok, limit):
                evidence = {n: page_text[n][left:right] for n, left, right in spans}
                candidates.append((stem, evidence, part))
        before = engine.status()
        start = time.perf_counter()
        vec, used = engine.encode([p[2] for p in candidates])
        elapsed = time.perf_counter() - start
        after = engine.status()
        if after['vectors'] - before['vectors'] != len(candidates):
            raise RuntimeError('Vector cache or duplicate passages invalidated timing')
        hits = []
        scores = np.asarray(query_vectors) @ np.asarray(vec).T
        for (stem, num, anchor, _), row in zip(PROBES, scores, strict=True):
            ranks = [
                i for i, (s, spans, _) in enumerate(candidates) if s == stem and anchor in spans.get(num, '')
            ]
            if not ranks:
                raise RuntimeError(f'Answer span missing in {stem} page {num}')
            hits.append(next(rank for rank, idx in enumerate(np.argsort(-row), 1) if idx in ranks))
        result = dict(
            limit=limit,
            chunks=len(candidates),
            source_tokens=source_tokens,
            processed_tokens=used,
            seconds=elapsed,
            source_tokens_s=source_tokens / elapsed,
            answer_ranks=hits,
            top3=sum(i <= 3 for i in hits),
        )
        results.append(result)
        print(
            f'{limit}: {len(candidates)} chunks, {source_tokens / elapsed:.1f} source tokens/s, '
            f'{elapsed:.2f} s, answer ranks {hits}',
            flush=True,
        )
    return results


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--cpu-check', action='store_true', help='Check retrieval offline on dynamic CPU ONNX'
    )
    parser.add_argument(
        '--apply', action='store_true', help='Compatibility flag; CLS512 is already the default'
    )
    parser.add_argument('--pdf-dir', type=Path, help='Directory with the three reference PDF files')
    args = parser.parse_args()
    folder = corpus_folder(args.pdf_dir)
    os.environ['EMBEDDING_RAM_CACHE'] = '0'
    from contextlib import ExitStack

    with ExitStack() as stack:
        if args.cpu_check:
            from hub_runtime.optimized import OptimizedBgeM3

            engine = OptimizedBgeM3(model_dir(), 'cpu', token_limit=512)
            stack.callback(engine.close)
            name = 'bge-m3:cpu'
        else:
            hub = EmbeddingHub()
            name = 'bge-m3:cls512'
            spec = hub.catalog()[name]
            if not spec.available:
                raise SystemExit(f'Missing profile: {spec.graph}')
            print(f'Loading {name}', flush=True)
            stack.callback(hub.close)
            engine = stack.enter_context(hub.use(name, autoload=True))
        stats = run(engine, folder, (240, 512))
        out = (
            model_dir() / 'benchmarks' / ('quick-bge-cpu.json' if args.cpu_check else 'quick-bge-cls512.json')
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        save_json(out, {name: {'providers': engine.providers, 'results': stats}})
        speedup = stats[1]['source_tokens_s'] / stats[0]['source_tokens_s']
        print(
            f'512 vs 240: {speedup:.2f}x; 2500 source tokens/s: '
            f'{"PASS" if stats[1]["source_tokens_s"] >= 2500 else "BELOW"}'
        )


if __name__ == '__main__':
    main()
