"""Dense retrieval followed by optional cross-encoding, through the HTTP contract."""

from examples.search import search


def test_retrieval_keeps_original_indices_when_reranking():
    def api(path, body):
        if path == '/v1/embeddings':
            assert body['input'] == ['query', 'a', 'b', 'c']
            return {
                'data': [
                    {'index': i, 'embedding': [x, y] + [0] * 1022}
                    for i, (x, y) in enumerate([(1, 0), (-1, 0), (0.6, 0.8), (1, 0)])
                ]
            }
        assert path == '/v1/rerank'
        assert body == {'query': 'query', 'documents': ['c', 'b']}
        return {'results': [{'index': 1, 'relevance_score': 0.9}, {'index': 0, 'relevance_score': 0.2}]}

    arguments = (api, 'query', ['a', 'b', 'c'])
    dense = search(*arguments, candidates=2)
    assert [row['index'] for row in dense] == [2, 1]
    result = search(*arguments, candidates=2, rerank=True)
    assert [row['index'] for row in result] == [1, 2]
    assert result[0] == {'index': 1, 'text': 'b', 'cosine': 0.6, 'relevance_score': 0.9}
