"""Stream text-only PDF chunks for BGE-M3; keep file, page and character offsets."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from hub_runtime.bulk import model_dir


def tokenizer():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(model_dir() / 'tokenizer.json'))
    tok.no_truncation()
    tok.no_padding()
    return tok


def chunks(text, tok, limit=512, overlap=24):
    enc = tok.encode(text, add_special_tokens=False)
    offsets = enc.offsets
    capacity = limit - tok.num_special_tokens_to_add(False)
    if not 0 <= overlap < capacity:
        raise ValueError('Invalid overlap or token limit')
    start = 0
    while start < len(offsets):
        end = min(len(offsets), start + capacity)
        # Slice the original text. A wordpiece can tokenize differently at a new boundary.
        while end > start:
            left, right = offsets[start][0], offsets[end - 1][1]
            part = text[left:right]
            if part and len(tok.encode(part).ids) <= limit:
                break
            end -= 1
        if end == start:
            raise ValueError('Cannot fit a token into the selected context')
        yield left, right, part
        if end == len(offsets):
            return
        start = max(start + 1, end - overlap)


def pages(path, first=1, last=None):
    cmd = ['pdftotext', '-f', str(first)]
    if last is not None:
        cmd += ['-l', str(last)]
    # Spool to disk so parsing 1,000 pages does not retain the entire PDF text in RAM.
    with tempfile.TemporaryFile(mode='w+t', encoding='utf8') as f:
        subprocess.run(cmd + ['-enc', 'UTF-8', str(path), '-'], stdout=f, check=True)
        f.seek(0)
        pending = ''
        page = first
        while block := f.read(65536):
            parts = (pending + block).split('\f')
            for part in parts[:-1]:
                yield page, ' '.join(part.split())
                page += 1
            pending = parts[-1]
        if pending.strip():
            yield page, ' '.join(pending.split())


def page_groups(source, size=4):
    from itertools import islice

    source = iter(source)
    while group := list(islice(source, size)):
        yield group


def passages(group, tok, limit):
    # Adjacent pages of the same PDF often contain one continuous section.
    # Keep the coordinates of each covered page for citations and evaluation.
    boundaries = []
    offset = 0
    for number, body in group:
        boundaries.append((number, offset, offset + len(body)))
        offset += len(body) + 1
    text = ' '.join(body for _, body in group)
    for left, right, part in chunks(text, tok, limit):
        spans = [
            (number, max(0, left - start), min(stop, right) - start)
            for number, start, stop in boundaries
            if max(start, left) < min(stop, right)
        ]
        yield spans, part


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('pdf', nargs='+', type=Path)
    p.add_argument('--source-map', type=Path, help='Write one source record per output vector')
    args = p.parse_args()
    from contextlib import ExitStack

    tok = tokenizer()
    with ExitStack() as stack:
        mapping = stack.enter_context(args.source_map.open('x', encoding='utf8')) if args.source_map else None
        for path in args.pdf:
            for group in page_groups(pages(path)):
                for spans, part in passages(group, tok, 512):
                    print(json.dumps(part, ensure_ascii=False))
                    if mapping:
                        print(
                            json.dumps(dict(file=str(path), page_spans=spans), ensure_ascii=False),
                            file=mapping,
                        )


if __name__ == '__main__':
    main()
