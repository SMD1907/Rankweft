"""Freeze the exact Rust tokenizer constructed by Transformers at export time."""

import hashlib
import json

from tokenizers import Tokenizer

SOURCES = (
    'config.json',
    'tokenizer.json',
    'tokenizer_config.json',
    'special_tokens_map.json',
    'sentencepiece.bpe.model',
)


def digests(root, profile):
    files = {f: root / f for f in SOURCES if (root / f).is_file()}
    files['compiled'] = profile / 'tokenizer.json'
    result = {}
    for key, path in files.items():
        with path.open('rb') as stream:
            result[key] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return result


def save_tokenizer(root, profile):
    from transformers import AutoTokenizer

    # Loading tokenizer.json alone skips XLM-R whitespace handling in the SDK.
    tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True, use_fast=True)
    raw = tokenizer.backend_tokenizer
    raw.no_truncation()
    raw.no_padding()
    raw.save(str(profile / 'tokenizer.json'))
    (profile / 'tokenizer-digests.json').write_text(json.dumps(digests(root, profile), sort_keys=True))


class FrozenTokenizer:
    """Expose just the unpadded batch contract shared by encode() and /api/tokenize."""

    def __init__(self, root, profile):
        expected = json.loads((profile / 'tokenizer-digests.json').read_text())
        if expected != digests(root, profile):
            raise RuntimeError('XDNA tokenizer changed. Export a fresh profile.')
        self.raw = Tokenizer.from_file(str(profile / 'tokenizer.json'))
        self.raw.no_truncation()
        self.raw.no_padding()
        self.pad_token_id = self.raw.token_to_id('<pad>')

    def __call__(self, texts, *, add_special_tokens=True, padding=False, truncation=False, verbose=False):
        if padding or truncation:
            raise ValueError('XDNA expects unpadded texts without truncation')
        rows = self.raw.encode_batch(texts, add_special_tokens=add_special_tokens)
        return {'input_ids': [row.ids for row in rows]}
