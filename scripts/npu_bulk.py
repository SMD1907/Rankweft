"""Encode a UTF-8 JSONL stream of strings via Model Hub. Output stays in input order."""

import argparse
import json
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hub_runtime.bulk import settings


def api(url, path, body=None, timeout=60):
    headers = {'Accept': 'application/json'}
    if body is not None:
        headers['Content-Type'] = 'application/json'
    req = Request(
        url.rstrip('/') + path,
        data=None if body is None else json.dumps(body, ensure_ascii=False).encode('utf-8'),
        headers=headers,
        method='GET' if body is None else 'POST',
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except HTTPError as exc:
        data = exc.read(3000).decode('utf8', 'replace')
        raise RuntimeError(f'HTTP {exc.code}: {data}') from exc


def encode_batches(url, model, texts, batch, concurrency):
    def request(items):
        response = api(
            url, '/v1/embeddings', {'model': model, 'input': items, 'encoding_format': 'base64'}, timeout=900
        )
        rows = response['data']
        if (
            response['variant'] != model
            or len(rows) != len(items)
            or any(r['index'] != i or len(r['embedding']) != 5464 for i, r in enumerate(rows))
        ):
            raise ValueError('Invalid embedding response')
        return rows, response['usage']['total_tokens']

    stream = iter(texts)
    pending = deque()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        while True:
            while len(pending) < concurrency:
                items = list(islice(stream, batch))
                if not items:
                    break
                pending.append(pool.submit(request, items))
            if not pending:
                return
            yield pending.popleft().result()


def main():
    defaults = settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8767')
    parser.add_argument('--model', default=defaults['model'])
    parser.add_argument('--batch', type=int, default=defaults['batch'])
    parser.add_argument('--concurrency', type=int, default=defaults['concurrency'])
    args = parser.parse_args()
    if not 1 <= args.batch <= 1024 or not 1 <= args.concurrency <= 64:
        parser.error('Invalid batch size or concurrency')
    for rows, _ in encode_batches(
        args.url, args.model, map(json.loads, sys.stdin), args.batch, args.concurrency
    ):
        for row in rows:
            print(json.dumps(row['embedding']))


if __name__ == '__main__':
    main()
