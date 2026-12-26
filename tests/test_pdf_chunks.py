from types import SimpleNamespace

from scripts.bge_pdf_chunks import chunks, passages


class CharTokenizer:
    def encode(self, text, add_special_tokens=True):
        return SimpleNamespace(
            ids=[0] * (len(text) + 2 * int(add_special_tokens)),
            offsets=[(i, i + 1) for i in range(len(text))],
        )

    def num_special_tokens_to_add(self, pair):
        return 2


def test_overlapping_chunks_cover_all_text_with_special_tokens():
    text = 'абвгдежзикл'
    parts = list(chunks(text, CharTokenizer(), limit=7, overlap=2))
    assert parts == [(0, 5, text[:5]), (3, 8, text[3:8]), (6, 11, text[6:])]
    assert list(chunks('', CharTokenizer())) == []


def test_cross_page_chunk_keeps_source_coordinates():
    pages = [(8, 'а' * 300), (9, 'б' * 300)]
    parts = list(passages(pages, CharTokenizer(), 512))
    assert parts[0][0] == [(8, 0, 300), (9, 0, 209)]
    assert parts[1][0] == [(9, 185, 300)]
