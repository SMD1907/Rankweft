from types import SimpleNamespace

import numpy as np

from hub_runtime.standalone import MODEL_NAME, VITIS, create_app


def test_reranker_health_and_inference():
    calls = []

    def tokenize(queries, documents, **kwargs):
        return {'input_ids': np.arange(len(documents), dtype=np.int64)[:, None]}

    def run(outputs, feed):
        calls.append(feed['input_ids'].shape)
        return [feed['input_ids'].astype(np.float32)]

    app = create_app(
        tokenize,
        SimpleNamespace(run=run),
        [SimpleNamespace(name='input_ids')],
        ['CPUExecutionProvider', VITIS],
    )
    client = app.test_client()
    health = client.get('/health').get_json()
    assert health['status'] == 'ok' and health['model'] == MODEL_NAME
    assert health['npu_assigned'] and health['reranker']['npu_assigned']
    payload = {'query': 'q', 'documents': ['a', 'b', 'a']}
    ranked = client.post('/v1/rerank', json=payload).get_json()['results']
    assert [item['index'] for item in ranked] == [1, 0, 2]
    empty = client.post('/v1/rerank', json={**payload, 'top_n': 0})
    assert empty.get_json()['results'] == [] and len(calls) == 2
