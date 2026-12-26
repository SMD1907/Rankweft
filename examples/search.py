"""Retrieve short texts in memory. Add --rerank when using the full Hub."""

import argparse
import json
import math
import os
from functools import partial

from hub_runtime.http_backend import Endpoint


def search(api, query, documents, *, candidates=3, rerank=False):
    if not documents or not 1 <= candidates <= 256:
        raise ValueError('Provide documents and a candidate count from 1 to 256')
    result = api('/v1/embeddings', {'input': [query, *documents]})
    vectors = [row['embedding'] for row in sorted(result['data'], key=lambda row: row['index'])]
    query_vector, *document_vectors = vectors
    # The server returns unit vectors, so their dot product is cosine similarity.
    rows = [
        {'index': index, 'text': text, 'cosine': math.sumprod(query_vector, vector)}
        for index, (text, vector) in enumerate(zip(documents, document_vectors, strict=True))
    ]
    shortlist = sorted(rows, key=lambda row: row['cosine'], reverse=True)[:candidates]
    if not rerank:
        return shortlist
    ranked = api('/v1/rerank', {'query': query, 'documents': [row['text'] for row in shortlist]})
    # Rerank indices refer to the shortlist, not the original collection.
    return [
        {**shortlist[row['index']], 'relevance_score': row['relevance_score']} for row in ranked['results']
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('query', nargs='?', default='Как выгрузить модель из памяти?')
    parser.add_argument('--url', default='http://127.0.0.1:8767')
    parser.add_argument('--rerank', action='store_true')
    args = parser.parse_args()
    documents = [
        'Вектор BGE-M3 содержит 1024 числа.',
        'Отправьте POST /api/unload, чтобы освободить память модели.',
        'Для поиска по текстовому слою используйте pdftotext.',
        'После простоя сервер автоматически выгружает модель.',
    ]
    endpoint = Endpoint(args.url, token=os.getenv('RANKWEFT_TOKEN'))
    rows = search(partial(endpoint.json, timeout=900), args.query, documents, rerank=args.rerank)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
