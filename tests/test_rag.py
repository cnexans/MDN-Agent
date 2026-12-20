import json
import math

import chromadb
import pandas as pd
import pytest
from chromadb.config import Settings

from backend.llm.chat import ChatModel
from backend.rag.embeddings import EmbeddingModel
from backend.rag.naive import NaiveRAG, Respuesta, build_prompt
from backend.rag.retriever import Chunk, DenseRetriever
from evaluacion import evaluar
from evaluacion.metricas import retrieval_metrics, summarize


class AxisEmbeddings(EmbeddingModel):
    """Embebe cada texto en un eje según la palabra clave que contiene: búsqueda predecible."""
    name = 'axis-model'
    WORDS = ['closure', 'promise', 'class']

    def embed(self, texts):
        self.tokens_used += len(texts)
        return [[1.0 if w in t.lower() else 0.01 for w in self.WORDS] for t in texts]


class EchoLLM(ChatModel):
    """Responde citando el primer chunk; el juez dice 'correcta' si la respuesta menciona la esperada."""
    name = 'echo'

    def complete(self, system, user):
        return 'Answer based on the context [1].'

    def generate(self, system, user, schema):
        verdict = 'correcta' if 'closure' in user.lower() else 'incorrecta'
        return schema(motivo='m', veredicto=verdict)


@pytest.fixture
def chroma(tmp_path):
    """Colección con un chunk por palabra clave, como la que arma el Ingestor."""
    client = chromadb.PersistentClient(path=str(tmp_path / 'db'), settings=Settings(anonymized_telemetry=False))
    col = client.create_collection('mdn_axis-model', metadata={'hnsw:space': 'cosine'})
    texts = ['Closures capture variables.', 'A promise represents a value.', 'A class is a template.']
    ids = ['guide/closures#001', 'guide/promises#001', 'guide/classes#001']
    col.add(ids=ids, documents=texts, embeddings=AxisEmbeddings().embed(texts),
            metadatas=[{'doc_id': i.split('#')[0], 'title': i.split('/')[1].split('#')[0].title(),
                        'heading': 'H', 'slug': 'Web/JavaScript/Guide/X'} for i in ids])
    return tmp_path / 'db'


# --- recuperación ----------------------------------------------------------

def test_retriever_returns_most_similar_first(chroma):
    retriever = DenseRetriever(AxisEmbeddings(), str(chroma), k=2)
    chunks = retriever.recuperar('how does a closure work?')
    assert [c.chunk_id for c in chunks] == ['guide/closures#001', chunks[1].chunk_id]
    assert len(chunks) == 2 and chunks[0].score > chunks[1].score
    assert chunks[0].text == 'Closures capture variables.' and chunks[0].title == 'Closures'
    assert chunks[0].url == 'https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide/X'


def test_retriever_batch_and_k(chroma):
    retriever = DenseRetriever(AxisEmbeddings(), str(chroma))
    results = retriever.recuperar_por_embeddings(AxisEmbeddings().embed(['promise', 'class']), k=1)
    assert [[c.chunk_id for c in r] for r in results] == [['guide/promises#001'], ['guide/classes#001']]


# --- naive RAG -------------------------------------------------------------

def test_build_prompt_numbers_context():
    chunks = [Chunk('a#1', 'Texto A', 0.9, title='A', heading='Uno'), Chunk('b#0', 'Texto B', 0.8, title='B')]
    prompt = build_prompt('¿Qué es?', chunks)
    assert prompt.startswith('Question: ¿Qué es?')
    assert '[1] A > Uno\nTexto A' in prompt and '[2] B\nTexto B' in prompt


def test_respuesta_citations():
    chunks = [Chunk('a', 't', 1.0), Chunk('b', 't', 1.0)]
    assert Respuesta('q', 'x [2] y [1][2]', chunks, '').citas == [2, 1]
    assert Respuesta('q', 'x [2]', chunks, '').citas_validas
    assert not Respuesta('q', 'x [3]', chunks, '').citas_validas      # cita a algo no recuperado
    assert not Respuesta('q', 'sin citas', chunks, '').citas_validas


def test_naive_rag_retrieves_and_answers(chroma):
    rag = NaiveRAG(DenseRetriever(AxisEmbeddings(), str(chroma)), EchoLLM(), k=1)
    resp = rag.responder('closure?')
    assert [c.chunk_id for c in resp.chunks] == ['guide/closures#001']
    assert 'Closures capture variables.' in resp.prompt and resp.citas == [1]


# --- métricas --------------------------------------------------------------

def test_retrieval_metrics():
    m = retrieval_metrics(['x', 'a', 'y', 'b'], ['a', 'b'], k=4)
    assert m['hit'] == 1 and m['recall'] == 1 and m['precision'] == 0.5 and m['mrr'] == 0.5
    ideal = 1 + 1 / math.log2(3)
    assert m['ndcg'] == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / ideal)


def test_retrieval_metrics_cut_at_k_and_miss():
    assert retrieval_metrics(['x', 'a'], ['a'], k=1) == {'hit': 0, 'recall': 0, 'precision': 0, 'mrr': 0, 'ndcg': 0}
    assert retrieval_metrics(['a'], ['a', 'b'], k=1)['recall'] == 0.5


def test_summarize_by_type():
    results = pd.DataFrame([
        {'tipo': 'single_chunk', 'veredicto': 'correcta', 'citas_validas': True, 'hit': 1.0},
        {'tipo': 'single_chunk', 'veredicto': 'parcial', 'citas_validas': False, 'hit': 0.0},
        {'tipo': 'fuera_de_dominio', 'veredicto': 'incorrecta', 'citas_validas': False, 'hit': None},
    ])
    out = summarize(results, ['tipo'])
    assert out.loc['single_chunk', 'n'] == 2 and out.loc['single_chunk', 'correccion'] == 0.75
    assert out.loc['single_chunk', 'hit'] == 0.5 and pd.isna(out.loc['fuera_de_dominio', 'hit'])


# --- evaluar.py ------------------------------------------------------------

def test_evaluar_end_to_end(chroma, tmp_path, monkeypatch):
    dataset = [
        {'id': 'sc-1', 'tipo': 'single_chunk', 'particion': 'prueba', 'idioma': 'en', 'grupo': 'sc-1',
         'pregunta': 'closure?', 'respuesta_esperada': 'r', 'chunk_ids': ['guide/closures#001']},
        {'id': 'sc-1-typo1', 'tipo': 'single_chunk', 'particion': 'prueba', 'idioma': 'en', 'grupo': 'sc-1',
         'pregunta': 'clousure promise?', 'respuesta_esperada': 'r', 'chunk_ids': ['guide/closures#001'],
         'variacion_de': 'sc-1'},
        {'id': 'fd-1', 'tipo': 'fuera_de_dominio', 'particion': 'prueba', 'idioma': 'es', 'grupo': 'fd-1',
         'pregunta': 'hola', 'respuesta_esperada': 'saluda'},
        {'id': 'cal-1', 'tipo': 'single_chunk', 'particion': 'calibracion', 'pregunta': 'class?',
         'respuesta_esperada': 'r', 'chunk_ids': ['guide/classes#001']},
    ]
    (tmp_path / 'dataset.json').write_text(json.dumps(dataset))
    monkeypatch.setattr(evaluar, 'OpenAIEmbeddings', lambda *a: AxisEmbeddings())
    monkeypatch.setattr(evaluar, 'OpenAIChat', lambda *a, **kw: EchoLLM())
    evaluar.main(['--dataset', str(tmp_path / 'dataset.json'), '--chroma-dir', str(chroma), '--k', '1',
                  '--collection', 'mdn_axis-model', '--resultados', str(tmp_path / 'res'), '--workers', '2'])

    (run,) = (tmp_path / 'res').iterdir()
    rows = [json.loads(line) for line in (run / 'respuestas.jsonl').read_text().splitlines()]
    assert [r['id'] for r in rows] == ['sc-1', 'sc-1-typo1', 'fd-1']          # solo la partición prueba
    assert rows[0]['hit'] == 1 and rows[0]['veredicto'] == 'correcta' and rows[0]['citas_validas']
    assert rows[1]['variante'] == 'typo' and rows[1]['hit'] == 0               # recuperó promise, no closure
    assert rows[2]['hit'] is None
    config = json.loads((run / 'config.json').read_text())
    assert config['preguntas'] == 3 and config['k'] == 1 and config['errores'] == 0
    resumen = json.loads((run / 'resumen.json').read_text())
    assert {r['tipo'] for r in resumen['por_tipo']} == {'single_chunk', 'fuera_de_dominio'}
    assert next(r for r in resumen['por_tipo'] if r['tipo'] == 'fuera_de_dominio')['hit'] is None
