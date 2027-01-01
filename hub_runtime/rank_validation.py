"""Validate reranking inputs before allocating or downloading a model."""

from .contracts import RANK_MODEL


def validate_rank_request(body):
    query, documents = body.get('query'), body.get('documents')
    if not isinstance(query, str) or not 1 <= len(query) <= 4096:
        raise ValueError('query must be a non-empty string (<=4096 chars)')
    if not isinstance(documents, list) or len(documents) > 256:
        raise ValueError('documents must be a list (<=256 items)')
    if body.get('model', RANK_MODEL) != RANK_MODEL:
        raise ValueError('Unsupported model')
    top_n = body.get('top_n')
    if top_n is not None and (type(top_n) is not int or top_n < 0):
        raise ValueError('top_n must be a non-negative integer')
    plain_docs = []
    for document in documents:
        text = (
            document
            if isinstance(document, str)
            else document.get('text')
            if isinstance(document, dict)
            else None
        )
        if not isinstance(text, str) or len(text) > 50000:
            raise ValueError('document must be a string or {"text": string}, <=50000 chars')
        plain_docs.append(text)
    return query, plain_docs, top_n
