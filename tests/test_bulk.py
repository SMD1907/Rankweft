import base64

import numpy as np

from scripts import npu_bulk


def test_bulk_order_and_partial_batch(monkeypatch):
    def fake(url, path, body, timeout):
        data = [
            {'index': i, 'embedding': base64.b64encode(np.full(1024, value, '<f4')).decode()}
            for i, value in enumerate(body['input'])
        ]
        return {'variant': body['model'], 'data': data, 'usage': {'total_tokens': len(data)}}

    monkeypatch.setattr(npu_bulk, 'api', fake)
    runs = list(npu_bulk.encode_batches('local', 'model', iter(range(19)), 4, 3))
    assert [tokens for _, tokens in runs] == [4, 4, 4, 4, 3]
    actual = [np.frombuffer(base64.b64decode(row['embedding']), '<f4')[0] for rows, _ in runs for row in rows]
    assert actual == list(range(19))
