import json
from types import SimpleNamespace

import chromadb
import pandas as pd
import pytest
from chromadb.config import Settings

from backend.rag.ingestion import main
from backend.rag.chunking.v0_headings import chunk
from backend.rag.ingestion.dataset import add_token_counts, enrich_dataset, load_dataset, read_chunks_csv, to_csv_frame
from backend.rag.embeddings import EmbeddingModel, OpenAIEmbeddings
from backend.rag.ingestion.ingestor import Ingestor, chunk_metadata
from backend.rag.ingestion.metrics import chunk_metrics
from tests.test_dataset import corpus  # noqa: F401  (fixture con un corpus mínimo)


def count_words(texts):
    return [len(t.split()) for t in texts]


class FakeEmbeddings(EmbeddingModel):
    """Vectores determinísticos sin llamar a ninguna API; registra cada llamada."""
    name = 'fake-model'

    def __init__(self, max_input_tokens=None):
        self.max_input_tokens = max_input_tokens
        self.calls = []

    def embed(self, texts):
        self.calls.append(texts)
        self.tokens_used += sum(len(t.split()) for t in texts)   # simula el uso que informa la API
        return [[float(len(t)), 1.0, float(sum(map(ord, t)) % 97)] for t in texts]


def csv_frame():
    return (load_dataset().pipe(enrich_dataset).pipe(chunk)
            .pipe(add_token_counts, count_words).pipe(to_csv_frame))


def open_collection(path, name):
    client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
    return client.get_collection(name)


# --- CSV -------------------------------------------------------------------

def test_csv_frame_ids_are_unique_and_lists_are_json(corpus):
    frame = csv_frame()
    assert frame['id'].is_unique
    assert frame['id'].iloc[0] == 'web/css/color#000'
    color = frame[frame.doc_id == 'web/css/color'].iloc[0]
    assert json.loads(color.edges) == ['web/css/margin']
    assert json.loads(color.internal_links)[0]['href'] == 'Web/CSS/margin#syntax'


def test_csv_round_trip(corpus, tmp_path):
    frame = csv_frame()
    frame.to_csv(tmp_path / 'chunks.csv', index=False)
    back = read_chunks_csv(tmp_path / 'chunks.csv')
    assert back['id'].tolist() == frame['id'].tolist()
    assert back['text'].tolist() == frame['text'].tolist()
    assert back['n_tokens'].tolist() == frame['n_tokens'].tolist()
    assert back['edges'].tolist() == frame['edges'].tolist()


# --- métricas --------------------------------------------------------------

def test_chunk_metrics(corpus):
    metrics = chunk_metrics(csv_frame(), max_input_tokens=3)
    assert metrics['documents'] == 3
    assert metrics['chunks'] == 7
    assert metrics['chunks_by_level'] == {'intro': 3, 'h2': 3, 'h3': 1}
    assert metrics['total_tokens'] == sum(csv_frame()['n_tokens'])
    assert metrics['chunks_over_token_limit'] > 0


# --- ingestor --------------------------------------------------------------

def test_ingestor_writes_chunks_with_metadata(corpus, tmp_path):
    frame = csv_frame()
    model = FakeEmbeddings()
    stats = Ingestor(model, tmp_path / 'chroma').run(frame)

    assert stats['collection'] == 'mdn_v0_headings_fake-model'
    assert stats['collection_count'] == len(frame)
    assert stats['api_tokens_used'] == model.tokens_used > 0
    assert stats['duration_s'] >= stats['embedding_s'] >= 0
    collection = open_collection(tmp_path / 'chroma', 'mdn_v0_headings_fake-model')
    got = collection.get(ids=['web/css/color#000'], include=['metadatas', 'documents'])
    meta = got['metadatas'][0]
    assert meta['slug'] == 'Web/CSS/color' and meta['chunk_id'] == 0
    assert json.loads(meta['edges']) == ['web/css/margin']
    assert got['documents'][0].startswith('Intro de color.')


def test_ingestor_is_idempotent(corpus, tmp_path):
    frame = csv_frame()
    Ingestor(FakeEmbeddings(), tmp_path / 'chroma').run(frame)
    stats = Ingestor(FakeEmbeddings(), tmp_path / 'chroma').run(frame)
    assert stats['collection_count'] == len(frame)


def test_ingestor_dry_run_does_not_embed_nor_write(corpus, tmp_path):
    model = FakeEmbeddings()
    stats = Ingestor(model, tmp_path / 'chroma').run(csv_frame(), dry_run=True)
    assert model.calls == []
    assert not (tmp_path / 'chroma').exists()
    assert stats['chunks_to_embed'] == 7
    assert 'collection_count' not in stats and 'api_tokens_used' not in stats


def test_ingestor_skips_empty_chunks(tmp_path):
    frame = pd.DataFrame({
        'id': ['a#000', 'a#001'], 'text': ['corto', '   '],
        'n_tokens': [1, 0], 'doc_id': 'a', 'chunk_id': [0, 1],
    })
    model = FakeEmbeddings()
    stats = Ingestor(model, tmp_path / 'chroma').run(frame)
    assert stats['skipped_empty'] == 1
    assert model.calls == [['corto']]


# --- modelo de embeddings ----------------------------------------------------

class StubOpenAIClient:
    """Imita client.embeddings.create sin llamar a la API."""
    def __init__(self):
        self.calls = []
        self.embeddings = self

    def create(self, input, model):
        self.calls.append(input)
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.0, 1.0]) for _ in input],
                               usage=SimpleNamespace(total_tokens=7 * len(input)))


def test_openai_embed_rejects_texts_over_token_limit():
    model = OpenAIEmbeddings()
    model.max_input_tokens = 3
    model._client = StubOpenAIClient()
    with pytest.raises(AssertionError, match='supera el máximo'):
        model.embed(['corto', 'uno dos tres cuatro cinco seis'])
    assert model._client.calls == []          # falla antes de llamar a la API


def test_openai_embed_returns_one_vector_per_text():
    model = OpenAIEmbeddings()
    model._client = StubOpenAIClient()
    assert model.embed(['a', 'b']) == [[0.0, 1.0], [0.0, 1.0]]


def test_openai_embed_accumulates_tokens_reported_by_api():
    model = OpenAIEmbeddings()
    model._client = StubOpenAIClient()
    model.embed(['a', 'b'])
    model.embed(['c'])
    assert model.tokens_used == 21


def test_ingestor_batches_by_size_and_tokens():
    frame = pd.DataFrame({'n_tokens': [5, 5, 5, 50, 5]})
    ingestor = Ingestor(FakeEmbeddings(), 'unused', batch_size=2, max_batch_tokens=20)
    assert [len(b) for b in ingestor.batches(frame)] == [2, 1, 1, 1]


def test_chunk_metadata_drops_empty_values_and_casts():
    meta = chunk_metadata({'doc_id': 'a', 'chunk_id': 3, 'heading': '', 'level': None, 'edges': '[]'})
    assert meta == {'doc_id': 'a', 'chunk_id': 3, 'edges': '[]'}


# --- CLI -------------------------------------------------------------------

def use_fake_model(monkeypatch, model):
    monkeypatch.setitem(main.EMBEDDING_MODELS, 'fake', lambda: model)


def test_main_dry_run_writes_nothing(corpus, tmp_path, caplog, monkeypatch):
    caplog.set_level('INFO')
    model = FakeEmbeddings()
    use_fake_model(monkeypatch, model)
    main.main(['--pattern', './files/**/*.md', '--dry-run', '--embedding-model', 'fake', '--csv', str(tmp_path / 'c.csv'),
               '--chroma-dir', str(tmp_path / 'db')], count_tokens=count_words)
    assert 'chunks' in caplog.text and 'ingest (dry run)' in caplog.text
    assert not (tmp_path / 'c.csv').exists() and not (tmp_path / 'db').exists()
    assert model.calls == []


def test_main_steps_separately(corpus, tmp_path, monkeypatch):
    use_fake_model(monkeypatch, FakeEmbeddings())
    args = ['--pattern', './files/**/*.md', '--embedding-model', 'fake', '--csv', str(tmp_path / 'c.csv'), '--chroma-dir', str(tmp_path / 'db')]
    main.main(['--step', 'chunk', *args], count_tokens=count_words)
    assert (tmp_path / 'c.csv').exists() and not (tmp_path / 'db').exists()

    main.main(['--step', 'ingest', *args], count_tokens=count_words)
    assert open_collection(tmp_path / 'db', 'mdn_v0_headings_fake-model').count() == 7


def test_default_corpus_is_javascript_guide():
    assert main.parse_args([]).pattern == './files/en-us/web/javascript/guide/**/*.md'


def test_chunker_versions_have_their_own_csv_and_collection():
    from backend.rag.chunking.versions import CHUNKERS, DEFAULT_CHUNKER, csv_path
    from backend.rag.ingestion.ingestor import default_collection_name
    assert DEFAULT_CHUNKER in CHUNKERS
    assert str(csv_path('v0_headings')) == 'data/chunks/v0_headings/chunks.csv'
    assert default_collection_name('text-embedding-3-small', 'v0_headings') == 'mdn_v0_headings_text-embedding-3-small'
    assert default_collection_name('a/b model', 'v9_x') == 'mdn_v9_x_a_b_model'
