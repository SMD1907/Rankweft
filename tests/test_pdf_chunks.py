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


def test_pdf_benchmark_does_not_read_adjacent_projects(tmp_path, monkeypatch):
    import pytest

    from benchmarks import quick_bge_pdf

    monkeypatch.setattr(quick_bge_pdf, 'ROOT', tmp_path / 'project')
    folder = tmp_path / 'ragctl/tests_data'
    folder.mkdir(parents=True)
    for name, *_ in quick_bge_pdf.PROBES:
        (folder / f'{name}.pdf').touch()
    with pytest.raises(SystemExit, match='--pdf-dir'):
        quick_bge_pdf.corpus_folder()
    assert quick_bge_pdf.corpus_folder(folder) == folder
