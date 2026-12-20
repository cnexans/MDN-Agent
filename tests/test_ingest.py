import pytest

import ingest
from backend.rag.ingestion import main as rag
from tests.test_dataset import corpus  # noqa: F401  (fixture con un corpus mínimo)
from tests.test_pipeline import FakeEmbeddings, count_words


def test_pattern_for_folder_and_document(corpus):
    assert ingest.pattern_for('files') == './files/**/*.md'
    assert ingest.pattern_for('files/en-us/web/css') == './files/en-us/web/css/**/*.md'
    assert ingest.pattern_for('files/en-us/web/css/color/index.md') == './files/en-us/web/css/color/index.md'


def test_pattern_for_rejects_paths_outside_cwd(corpus):
    with pytest.raises(ValueError, match='fuera del directorio'):
        ingest.pattern_for('..')


def test_ingest_document_only_processes_that_document(corpus, tmp_path, monkeypatch):
    model = FakeEmbeddings()
    monkeypatch.setitem(rag.EMBEDDING_MODELS, 'fake', lambda: model)
    monkeypatch.setattr(rag, 'tiktoken_counter', lambda: count_words)
    ingest.main(['files/en-us/web/css/color/index.md', '--embedding-model', 'fake',
                 '--csv', str(tmp_path / 'c.csv'), '--chroma-dir', str(tmp_path / 'db')])
    chunks = rag.read_chunks_csv(tmp_path / 'c.csv')
    assert set(chunks.doc_id) == {'web/css/color'}
    assert sum(len(call) for call in model.calls) == 4


def test_ingest_without_path_uses_javascript_guide(monkeypatch):
    seen = []
    monkeypatch.setattr(rag, 'main', seen.append)
    monkeypatch.setattr(ingest.Path, 'exists', lambda self: True)
    ingest.main(['--dry-run'])
    assert seen == [['--pattern', './files/en-us/web/javascript/guide/**/*.md', '--dry-run']]
