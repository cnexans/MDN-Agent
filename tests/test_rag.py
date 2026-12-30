import json
import math

import chromadb
import pandas as pd
import pytest
from chromadb.config import Settings

from backend.llm.chat import ChatModel
from backend.rag.embeddings import EmbeddingModel
from backend.rag.v0_naive import Answer, NaiveRAG, build_prompt
from backend.rag.retrieval import Chunk, DenseRetriever
from backend.rag import versions
from evaluacion import evaluar
from evaluacion.metrics import retrieval_metrics, summarize


class AxisEmbeddings(EmbeddingModel):
    """Embebe cada texto en un eje según la palabra clave que contiene: búsqueda predecible."""
    name = 'axis-model'
    WORDS = ['closure', 'promise', 'class']

    def embed(self, texts):
        self.tokens_used += len(texts)
        return [[1.0 if w in t.lower() else 0.01 for w in self.WORDS] for t in texts]


class EchoLLM(ChatModel):
    """Responde citando el primer chunk; el juez dice 'correct' si la respuesta menciona la esperada."""
    name = 'echo'

    def __init__(self, spec='fake:echo'):
        self.spec = spec

    def complete(self, system, user, history=None):
        self.history = history
        return 'Answer based on the context [1].'

    def generate(self, system, user, schema):
        verdict = 'correct' if 'closure' in user.lower() else 'incorrect'
        return schema(reason='m', verdict=verdict)


@pytest.fixture
def chroma(tmp_path):
    """Colección con un chunk por palabra clave, como la que arma el Ingestor."""
    client = chromadb.PersistentClient(path=str(tmp_path / 'db'), settings=Settings(anonymized_telemetry=False))
    col = client.create_collection('mdn_v0_headings_axis-model', metadata={'hnsw:space': 'cosine'})
    texts = ['Closures capture variables.', 'A promise represents a value.', 'A class is a template.']
    ids = ['guide/closures#001', 'guide/promises#001', 'guide/classes#001']
    col.add(ids=ids, documents=texts, embeddings=AxisEmbeddings().embed(texts),
            metadatas=[{'doc_id': i.split('#')[0], 'title': i.split('/')[1].split('#')[0].title(),
                        'heading': 'H', 'slug': 'Web/JavaScript/Guide/X'} for i in ids])
    return tmp_path / 'db'


# --- recuperación ----------------------------------------------------------

def test_retriever_reads_a_working_copy_and_leaves_the_index_untouched(chroma):
    """Chroma escribe en chroma.sqlite3 al abrirlo: el índice versionado no tiene que cambiar al consultarlo."""
    from backend.rag.retrieval.index import read_only_client
    before = {p: p.read_bytes() for p in chroma.rglob('*') if p.is_file()}
    retriever = DenseRetriever(AxisEmbeddings(), str(chroma), 'mdn_v0_headings_axis-model', k=1)
    assert retriever.retrieve('what is a closure?')[0].chunk_id == 'guide/closures#001'
    assert {p: p.read_bytes() for p in chroma.rglob('*') if p.is_file()} == before
    assert read_only_client(chroma) is read_only_client(str(chroma))       # una copia por proceso


def test_read_only_client_fails_on_a_missing_index(tmp_path):
    from backend.rag.retrieval.index import read_only_client
    with pytest.raises(FileNotFoundError):
        read_only_client(tmp_path / 'no-existe')


def test_retriever_returns_most_similar_first(chroma):
    retriever = DenseRetriever(AxisEmbeddings(), str(chroma), k=2)
    chunks = retriever.retrieve('how does a closure work?')
    assert [c.chunk_id for c in chunks] == ['guide/closures#001', chunks[1].chunk_id]
    assert len(chunks) == 2 and chunks[0].score > chunks[1].score
    assert chunks[0].text == 'Closures capture variables.' and chunks[0].title == 'Closures'
    assert chunks[0].url == 'https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide/X'


def test_retriever_batch_and_k(chroma):
    retriever = DenseRetriever(AxisEmbeddings(), str(chroma))
    results = retriever.retrieve_by_embeddings(AxisEmbeddings().embed(['promise', 'class']), k=1)
    assert [[c.chunk_id for c in r] for r in results] == [['guide/promises#001'], ['guide/classes#001']]


# --- naive RAG -------------------------------------------------------------

def test_build_prompt_numbers_context():
    chunks = [Chunk('a#1', 'Texto A', 0.9, title='A', heading='Uno'), Chunk('b#0', 'Texto B', 0.8, title='B')]
    prompt = build_prompt('¿Qué es?', chunks)
    assert prompt.startswith('Question: ¿Qué es?')
    assert '[1] A > Uno\nTexto A' in prompt and '[2] B\nTexto B' in prompt


def test_answer_citations():
    chunks = [Chunk('a', 't', 1.0), Chunk('b', 't', 1.0)]
    assert Answer('q', 'x [2] y [1][2]', chunks, '').citations == [2, 1]
    assert Answer('q', 'x [2]', chunks, '').valid_citations
    assert not Answer('q', 'x [3]', chunks, '').valid_citations      # cita a algo no recuperado
    assert not Answer('q', 'no citations', chunks, '').valid_citations


def test_naive_rag_retrieves_and_answers(chroma):
    rag = NaiveRAG(DenseRetriever(AxisEmbeddings(), str(chroma)), EchoLLM(), k=1)
    answer = rag.answer('closure?')
    assert [c.chunk_id for c in answer.chunks] == ['guide/closures#001']
    assert 'Closures capture variables.' in answer.prompt and answer.citations == [1]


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
        {'tipo': 'single_chunk', 'verdict': 'correct', 'valid_citations': True, 'hit': 1.0},
        {'tipo': 'single_chunk', 'verdict': 'partial', 'valid_citations': False, 'hit': 0.0},
        {'tipo': 'fuera_de_dominio', 'verdict': 'incorrect', 'valid_citations': False, 'hit': None},
    ])
    out = summarize(results, ['tipo'])
    assert out.loc['single_chunk', 'n'] == 2 and out.loc['single_chunk', 'correctness'] == 0.75
    assert out.loc['single_chunk', 'hit'] == 0.5 and pd.isna(out.loc['fuera_de_dominio', 'hit'])


# --- evaluar.py ------------------------------------------------------------

def fake_version(chroma_dir='data/chroma', collection=None, k=None, min_score=None):
    """Versión falsa con la misma firma que las de backend/rag/versions.py: k=2 y sin umbral por defecto."""
    k = k or 2
    return NaiveRAG(DenseRetriever(AxisEmbeddings(), chroma_dir, collection, k), EchoLLM(), k, min_score)


def serve(monkeypatch, rag_factory):
    """Levanta la API con una versión falsa (v0_naive) y hace que evaluar.py la llame a través de un TestClient."""
    from fastapi.testclient import TestClient
    from backend.api.main import create_app
    app = create_app(rag_factories={'v0_naive': rag_factory}, default_version='v0_naive', api_keys={'clave': 'evaluacion'})
    monkeypatch.setattr(evaluar, 'load_dotenv', lambda *a, **kw: None)
    monkeypatch.setenv('EVAL_API_KEY', 'clave')
    monkeypatch.setattr(evaluar, 'api_client', lambda url, key: TestClient(app, headers={'X-API-Key': key}))
    monkeypatch.setattr(evaluar, 'create_chat', lambda spec, **kw: EchoLLM(spec))


def test_evaluar_goes_through_the_api_with_the_version_config(chroma, tmp_path, monkeypatch):
    dataset = [{'id': 'c-1', 'tipo': 'single_chunk', 'particion': 'prueba', 'pregunta': 'closure?',
                'respuesta_esperada': 'r', 'chunk_ids': ['guide/closures#001']}]
    (tmp_path / 'dataset.json').write_text(json.dumps(dataset))
    serve(monkeypatch, lambda: fake_version(str(chroma), 'mdn_v0_headings_axis-model', k=3, min_score=0.9))
    evaluar.main(['--system', 'v0_naive', '--dataset', str(tmp_path / 'dataset.json'), '--results', str(tmp_path / 'r')])
    (run,) = (tmp_path / 'r').iterdir()
    config = json.loads((run / 'config.json').read_text())
    assert (config['k'], config['min_score'], config['route']) == (3, 0.9, '/v0/predict')   # los de la versión
    row = json.loads((run / 'answers.jsonl').read_text().splitlines()[0])
    assert [c['chunk_id'] for c in row['retrieved']] == ['guide/closures#001']   # la API aplicó el umbral 0.9
    assert row['trace_id'] and 'config' not in row and 'contexts' not in row


def test_evaluar_fails_fast_when_the_api_is_down(tmp_path, monkeypatch):
    import httpx
    (tmp_path / 'dataset.json').write_text(json.dumps([]))
    monkeypatch.setattr(evaluar, 'load_dotenv', lambda *a, **kw: None)
    monkeypatch.setenv('EVAL_API_KEY', 'clave')
    monkeypatch.setattr(evaluar, 'api_client', lambda url, key: httpx.Client(base_url='http://127.0.0.1:9'))
    with pytest.raises(SystemExit, match='make api'):
        evaluar.main(['--dataset', str(tmp_path / 'dataset.json'), '--results', str(tmp_path / 'r')])


def test_versions_share_one_signature_and_api_uses_version_config(monkeypatch):
    import inspect
    from backend.api import main as api
    for build in versions.VERSIONS.values():
        assert list(inspect.signature(build).parameters) == ['chroma_dir', 'collection', 'k', 'min_score']
    built = []
    monkeypatch.setitem(versions.VERSIONS, 'v0_naive', lambda *a, **kw: built.append((a, kw)))
    monkeypatch.setattr(api, 'VERSIONS', versions.VERSIONS)
    api.default_factories('data/chroma')['v0_naive']()
    assert built == [(('data/chroma',), {})]                         # sin k ni umbral: los de la versión


def test_evaluar_end_to_end(chroma, tmp_path, monkeypatch):
    dataset = [
        {'id': 'sc-1', 'tipo': 'single_chunk', 'particion': 'prueba', 'idioma': 'en', 'grupo': 'sc-1',
         'pregunta': 'closure?', 'respuesta_esperada': 'r', 'chunk_ids': ['guide/closures#001'],
         'slugs': ['Web/JavaScript/Guide/X']},
        {'id': 'sc-1-typo1', 'tipo': 'single_chunk', 'particion': 'prueba', 'idioma': 'en', 'grupo': 'sc-1',
         'pregunta': 'clousure promise?', 'respuesta_esperada': 'r', 'chunk_ids': ['guide/closures#001'],
         'variacion_de': 'sc-1', 'variacion': 'errores_ortograficos'},
        {'id': 'fd-1', 'tipo': 'fuera_de_dominio', 'particion': 'prueba', 'idioma': 'es', 'grupo': 'fd-1',
         'pregunta': 'hola', 'respuesta_esperada': 'saluda'},
        {'id': 'cal-1', 'tipo': 'single_chunk', 'particion': 'calibracion', 'pregunta': 'class?',
         'respuesta_esperada': 'r', 'chunk_ids': ['guide/classes#001']},
    ]
    (tmp_path / 'dataset.json').write_text(json.dumps(dataset))
    serve(monkeypatch, lambda: fake_version(str(chroma), 'mdn_v0_headings_axis-model', k=1))
    evaluar.main(['--system', 'v0_naive', '--dataset', str(tmp_path / 'dataset.json'),
                  '--results', str(tmp_path / 'res'), '--workers', '2'])

    (run,) = (tmp_path / 'res').iterdir()
    rows = [json.loads(line) for line in (run / 'answers.jsonl').read_text().splitlines()]
    assert [r['id'] for r in rows] == ['sc-1', 'sc-1-typo1', 'fd-1']          # solo la partición prueba
    assert rows[0]['hit'] == 1 and rows[0]['verdict'] == 'correct' and rows[0]['valid_citations']
    assert rows[0]['doc_hit'] == 1 and rows[0]['origen'] == 'chunk'
    assert rows[1]['variant'] == 'typo' and rows[1]['hit'] == 0               # recuperó promise, no closure
    assert rows[2]['hit'] is None
    config = json.loads((run / 'config.json').read_text())
    assert config['questions'] == 3 and config['k'] == 1 and config['errors'] == 0
    assert config['system'] == 'v0_naive' and config['tokens']['generation'] == 0
    assert config['judges'] == ['openai:gpt-6.1-terra', 'openai:gpt-6.1-sol'] and config['ragas'] is None   # JUDGE_MODELS
    assert rows[0]['verdicts'] == {'openai:gpt-6.1-terra': 'correct', 'openai:gpt-6.1-sol': 'correct'}
    assert rows[0]['judge_agreement']
    assert 'contexts' not in rows[0]                                          # los textos no se guardan
    summary = json.loads((run / 'summary.json').read_text())
    assert {r['tipo'] for r in summary['by_type']} == {'single_chunk', 'fuera_de_dominio'}
    assert next(r for r in summary['by_type'] if r['tipo'] == 'fuera_de_dominio')['hit'] is None


# --- barrido de top-k ------------------------------------------------------

def test_pick_k_prefers_smallest_within_tolerance():
    from evaluacion.topk_sweep import pick_k
    scores = pd.Series({1: 0.5, 3: 0.795, 5: 0.80, 10: 0.81})
    assert pick_k(scores, 0.02) == 3 and pick_k(scores, 0.0) == 10


def test_topk_sweep_end_to_end(chroma, tmp_path, monkeypatch):
    from evaluacion import topk_sweep
    dataset = [
        {'id': 'c-1', 'tipo': 'single_chunk', 'particion': 'calibracion', 'idioma': 'en', 'pregunta': 'closure?',
         'respuesta_esperada': 'r', 'chunk_ids': ['guide/closures#001'], 'slugs': ['Web/JavaScript/Guide/X']},
        {'id': 'c-2', 'tipo': 'multi_chunk', 'particion': 'calibracion', 'idioma': 'es', 'origen': 'titulo',
         'pregunta': 'promise class?', 'respuesta_esperada': 'r',
         'chunk_ids': ['guide/promises#001', 'guide/classes#001'], 'slugs': ['Web/JavaScript/Guide/X']},
        {'id': 'c-3', 'tipo': 'fuera_de_dominio', 'particion': 'calibracion', 'pregunta': 'hola', 'respuesta_esperada': 's'},
        {'id': 'p-1', 'tipo': 'single_chunk', 'particion': 'prueba', 'pregunta': 'class?', 'respuesta_esperada': 'r',
         'chunk_ids': ['guide/classes#001']},
    ]
    (tmp_path / 'dataset.json').write_text(json.dumps(dataset))
    monkeypatch.setitem(versions.VERSIONS, 'v0_naive', fake_version)
    monkeypatch.setattr(topk_sweep, 'create_chat', lambda spec, **kw: EchoLLM(spec))
    config = topk_sweep.main(['--system', 'v0_naive', '--dataset', str(tmp_path / 'dataset.json'), '--chroma-dir', str(chroma),
                              '--collection', 'mdn_v0_headings_axis-model', '--results', str(tmp_path / 'res'),
                              '--ks', '1', '3', '--answer-ks', '1', '2', '--workers', '2'])
    (run,) = (tmp_path / 'res').iterdir()
    retrieval = pd.read_csv(run / 'retrieval.csv')
    assert sorted(retrieval['k'].unique()) == [1, 2, 3] and set(retrieval['id']) == {'c-1', 'c-2'}
    multi = retrieval[retrieval['id'] == 'c-2'].set_index('k')['recall']
    assert multi[1] == 0.5 and multi[3] == 1.0                     # el segundo chunk entra con k más grande
    assert (run / 'answers_k1.jsonl').exists() and (run / 'answers_k2.jsonl').exists()
    assert config['criterion'] == 'correctness' and config['best_k'] == 1   # el juez falso no cambia con k
    report = (run / 'report.md').read_text()
    assert '**k óptimo: 1**' in report and 'titulo' in report

    from evaluacion import plots
    written = plots.main(['--system', 'v0_naive', '--dataset', str(tmp_path / 'dataset.json'), '--results', str(tmp_path / 'res'),
                          '--out', str(tmp_path / 'fig')])
    assert sorted(p.name for p in written) == ['correctness_at_k.png', 'recall_at_k.png']   # sin corridas para comparar
    assert all(p.stat().st_size > 0 for p in written)


# --- panel de jueces -------------------------------------------------------

class FixedJudge(ChatModel):
    """Juez que siempre da el mismo veredicto (o falla)."""
    name = 'fixed'

    def __init__(self, spec, verdict):
        self.spec, self.verdict = spec, verdict

    def generate(self, system, user, schema):
        if self.verdict is None:
            raise RuntimeError('caído')
        return schema(reason=self.spec, verdict=self.verdict)


@pytest.mark.parametrize('verdicts, expected', [
    (['correct'], 'correct'),
    (['correct', 'incorrect'], 'incorrect'),            # empate: el más severo
    (['correct', 'partial'], 'partial'),
    (['correct', 'correct', 'incorrect'], 'correct'),   # mayoría
    (['correct', 'partial', 'incorrect'], 'partial'),
])
def test_aggregate_is_conservative_median(verdicts, expected):
    assert evaluar.aggregate(verdicts) == expected


def test_evaluate_question_with_judge_panel(chroma):
    rag = NaiveRAG(DenseRetriever(AxisEmbeddings(), str(chroma), 'mdn_v0_headings_axis-model', 1), EchoLLM(), 1)
    q = {'id': 'q', 'tipo': 'single_chunk', 'particion': 'prueba', 'pregunta': 'closure?', 'respuesta_esperada': 'r',
         'chunk_ids': ['guide/closures#001']}
    chunks = rag.retriever.retrieve(q['pregunta'], 1)
    judges = [FixedJudge('a:1', 'correct'), FixedJudge('b:2', 'partial'), FixedJudge('c:3', None)]
    row = evaluar.evaluate_question(q, chunks, rag, judges, 1)
    assert row['verdicts'] == {'a:1': 'correct', 'b:2': 'partial', 'c:3': None}
    assert row['verdict'] == 'partial' and not row['judge_agreement'] and 'error' not in row
    assert row['reasons']['c:3'].startswith('RuntimeError')
    row = evaluar.evaluate_question(q, chunks, rag, [FixedJudge('c:3', None)], 1)
    assert 'ningún juez' in row['error']


def test_judge_columns_and_summary():
    results = pd.DataFrame([
        {'tipo': 't', 'verdict': 'partial', 'valid_citations': True, 'judge_agreement': False,
         'verdicts': {'a:1': 'correct', 'b:2': 'partial'}, 'ragas_faithfulness': 0.5},
        {'tipo': 't', 'verdict': 'correct', 'valid_citations': True, 'judge_agreement': True,
         'verdicts': {'a:1': 'correct', 'b:2': 'correct'}, 'ragas_faithfulness': 1.0},
    ])
    with_error = pd.concat([results, pd.DataFrame([{'tipo': 't', 'error': 'RateLimitError'}])], ignore_index=True)
    assert evaluar.add_judge_columns(with_error, ['a:1', 'b:2'])['judge:a:1'].tolist()[:2] == [1.0, 1.0]
    out = summarize(evaluar.add_judge_columns(results, ['a:1', 'b:2']), ['tipo'])
    assert out.loc['t', 'judge:a:1'] == 1.0 and out.loc['t', 'judge:b:2'] == 0.75
    assert out.loc['t', 'judge_agreement'] == 0.5 and out.loc['t', 'ragas_faithfulness'] == 0.75


# --- umbral de relevancia --------------------------------------------------

def test_filter_by_score_and_empty_context():
    from backend.rag.retrieval import filter_by_score
    chunks = [Chunk('a#1', 'x', 0.6), Chunk('b#1', 'y', 0.3)]
    assert [c.chunk_id for c in filter_by_score(chunks, 0.4)] == ['a#1']
    assert filter_by_score(chunks, None) == chunks and filter_by_score(chunks, 0) == chunks
    assert filter_by_score(chunks, 0.9) == []
    assert build_prompt('q', []).endswith('Context:\n(no relevant documentation was found)')


def test_naive_rag_applies_min_score_when_retrieving(chroma):
    retriever = DenseRetriever(AxisEmbeddings(), str(chroma), 'mdn_v0_headings_axis-model', 3)
    rag = NaiveRAG(retriever, EchoLLM(), k=3, min_score=0.9)
    answer = rag.answer('closure?')
    assert [c.chunk_id for c in answer.chunks] == ['guide/closures#001']        # los otros dos no pasan
    assert rag.describe()['min_score'] == 0.9
    assert rag.answer('hola').chunks == []                                      # nada relevante: contexto vacío


def test_threshold_sweep_end_to_end(chroma, tmp_path, monkeypatch):
    from evaluacion import threshold_sweep
    dataset = [
        {'id': 'c-1', 'tipo': 'single_chunk', 'particion': 'calibracion', 'pregunta': 'closure?',
         'respuesta_esperada': 'r', 'chunk_ids': ['guide/closures#001']},
        {'id': 'f-1', 'tipo': 'fuera_de_dominio', 'particion': 'calibracion', 'categoria': 'saludos',
         'pregunta': 'hola', 'respuesta_esperada': 's'},
    ]
    (tmp_path / 'dataset.json').write_text(json.dumps(dataset))
    monkeypatch.setitem(versions.VERSIONS, 'v0_naive', fake_version)
    monkeypatch.setattr(threshold_sweep, 'create_chat', lambda spec, **kw: EchoLLM(spec))
    config = threshold_sweep.main(['--system', 'v0_naive', '--dataset', str(tmp_path / 'dataset.json'), '--chroma-dir', str(chroma),
                                   '--collection', 'mdn_v0_headings_axis-model', '--results', str(tmp_path / 'res'),
                                   '--k', '2', '--thresholds', '0', '0.9', '--answer-thresholds', '0', '0.9'])
    (run,) = (tmp_path / 'res').iterdir()
    gating = pd.read_csv(run / 'gating.csv').set_index('threshold')
    assert gating.loc[0.0, 'correct_rejection'] == 0 and gating.loc[0.9, 'correct_rejection'] == 1
    assert gating.loc[0.9, 'false_rejection'] == 0 and gating.loc[0.9, 'recall'] == 1
    assert (run / 'answers_t0.9.jsonl').exists() and config['criterion'] == 'correctness'
    assert config['best_threshold'] == 0.0            # el juez falso no cambia: gana el umbral más bajo
    assert '**Umbral elegido: 0**' in (run / 'report.md').read_text()


# --- modo fracción ---------------------------------------------------------

def questions_in_groups():
    """3 tipos; cada grupo con una pregunta en 3 idiomas."""
    return [{'id': f'{t}-{g}-{lang}', 'tipo': t, 'grupo': f'{t}-{g}'}
            for t, n in [('single_chunk', 8), ('multi_chunk', 4), ('fuera_de_dominio', 1)]
            for g in range(n) for lang in ('en', 'es', 'pt')]


def test_sample_fraction_takes_whole_groups_of_each_type():
    questions = questions_in_groups()
    sample = evaluar.sample_fraction(questions, 0.5)
    groups = {q['grupo'] for q in sample}
    assert sum(g.startswith('single') for g in groups) == 4 and sum(g.startswith('multi') for g in groups) == 2
    assert sum(g.startswith('fuera') for g in groups) == 1                       # al menos un grupo por tipo
    assert len(sample) == 3 * len(groups)                                        # con todas sus traducciones
    assert sample == evaluar.sample_fraction(questions, 0.5)                     # siempre las mismas
    small = evaluar.sample_fraction(questions, 0.25)
    assert {q['id'] for q in small} < {q['id'] for q in sample}                  # la chica es parte de la grande
    assert evaluar.sample_fraction(questions, 0.5, seed=1) != sample


def test_compare_with_baseline_is_paired_on_common_questions(tmp_path):
    from evaluacion.generation.files import write_jsonl
    write_jsonl(tmp_path / 'answers.jsonl', [
        {'id': 'a', 'verdict': 'partial', 'recall': 0.5},
        {'id': 'b', 'verdict': 'incorrect', 'recall': 0.0},
        {'id': 'c', 'verdict': 'correct'},
        {'id': 'x', 'verdict': 'correct', 'recall': 1.0},                         # no está en la corrida nueva
    ])
    results = pd.DataFrame([
        {'id': 'a', 'tipo': 'single_chunk', 'grupo': 'g1', 'verdict': 'correct', 'recall': 1.0},
        {'id': 'b', 'tipo': 'single_chunk', 'grupo': 'g2', 'verdict': 'correct', 'recall': 1.0},
        {'id': 'c', 'tipo': 'fuera_de_dominio', 'grupo': 'g3', 'verdict': 'correct'},
    ])
    out = evaluar.compare_with_baseline(results, tmp_path)
    assert out.loc['todas', 'n'] == 3 and out.loc['todas', 'diff'] == 0.5
    assert out.loc['single_chunk', 'baseline_correctness'] == 0.25 and out.loc['single_chunk', 'diff'] == 0.75
    assert out.loc['single_chunk', 'baseline_recall'] == 0.25 and out.loc['single_chunk', 'recall'] == 1.0
    assert out.loc['fuera_de_dominio', 'ci_low'] == out.loc['fuera_de_dominio', 'ci_high'] == 0
    with pytest.raises(SystemExit):
        evaluar.compare_with_baseline(results.assign(id=['p', 'q', 'r']), tmp_path)


def test_bootstrap_ci_resamples_whole_groups():
    from evaluacion.metrics import bootstrap_ci
    values = [1.0, 1.0, 1.0, 0.0]
    assert bootstrap_ci(values, ['g', 'g', 'g', 'h'])[0] == 0.0            # a veces sale solo el grupo h
    assert bootstrap_ci([0.5] * 4, list('abcd')) == (0.5, 0.5)


# --- v2: reescritura de la query ------------------------------------------

class FakeRewriter(ChatModel):
    """Reescribe a lo que se le indique (o falla con ValueError, como un rechazo del modelo)."""
    name = 'rewriter'

    def __init__(self, queries):
        self.queries, self.calls = queries, []

    def generate(self, system, user, schema):
        self.calls.append(user)
        self._set_last_usage({'input': 10, 'cached': 0, 'output': 2, 'reasoning': 0})
        if self.queries is None:
            raise ValueError('rechazo')
        return schema(queries=self.queries)


def rewriting_rag(chroma, queries, prompt='rewrite', k=1, min_score=None):
    from backend.rag.v2_query_rewriting import QueryRewritingRAG
    retriever = DenseRetriever(AxisEmbeddings(), str(chroma), 'mdn_v0_headings_axis-model', k)
    return QueryRewritingRAG(retriever, EchoLLM(), FakeRewriter(queries), prompt, k, min_score)


def test_query_rewriting_searches_with_the_rewrite_and_answers_the_question(chroma):
    rag = rewriting_rag(chroma, ['how does a promise work'])
    answer = rag.answer('¿cómo funciona una promesa?')
    assert [c.chunk_id for c in answer.chunks] == ['guide/promises#001']        # buscó con la reescritura
    assert answer.prompt.startswith('Question: ¿cómo funciona una promesa?')    # responde la original
    assert answer.queries == ['how does a promise work'] and answer.rewrite_usage['input'] == 10
    assert rag.describe()['rewrite_prompt'] == 'rewrite'


def test_query_rewriting_sees_history_and_merges_queries(chroma):
    rag = rewriting_rag(chroma, ['promise', 'class'], prompt='multi_query', k=3)
    history = [{'role': 'user', 'content': 'hablemos de closures'}, {'role': 'assistant', 'content': 'dale'}]
    answer = rag.answer('closure?', history=history)
    assert 'user: hablemos de closures' in rag.rewriter.calls[0] and rag.rewriter.calls[0].endswith('Message: closure?')
    assert answer.queries == ['closure?', 'promise', 'class']                    # multi_query suma la original
    # cada chunk con su mejor similitud: los tres quedan arriba (cada uno es el mejor de una query), sin repetir
    assert sorted(c.chunk_id for c in answer.chunks) == ['guide/classes#001', 'guide/closures#001', 'guide/promises#001']
    assert all(c.score > 0.99 for c in answer.chunks)
    assert [c.score for c in answer.chunks] == sorted((c.score for c in answer.chunks), reverse=True)


def test_query_rewriting_falls_back_to_the_question(chroma):
    rag = rewriting_rag(chroma, None)
    assert rag.answer('closure?').queries == ['closure?']
    with pytest.raises(ValueError, match='inválido'):
        rewriting_rag(chroma, [], prompt='otro')


def test_api_and_evaluar_record_the_rewrite(chroma, tmp_path, monkeypatch):
    dataset = [{'id': f'c-{i}', 'tipo': 'single_chunk', 'particion': 'prueba', 'grupo': f'g{i}', 'pregunta': 'promesa?',
                'respuesta_esperada': 'r', 'chunk_ids': ['guide/promises#001']} for i in range(4)]
    (tmp_path / 'dataset.json').write_text(json.dumps(dataset))
    (tmp_path / 'base').mkdir()
    (tmp_path / 'base' / 'config.json').write_text(json.dumps({'judges': ['openai:gpt-6.1-terra']}))
    from evaluacion.generation.files import write_jsonl
    write_jsonl(tmp_path / 'base' / 'answers.jsonl',
                [{'id': q['id'], 'verdict': 'correct', 'recall': 0.0} for q in dataset])
    serve(monkeypatch, lambda: rewriting_rag(chroma, ['promise']))
    evaluar.main(['--system', 'v0_naive', '--dataset', str(tmp_path / 'dataset.json'), '--results', str(tmp_path / 'r'),
                  '--fraction', '0.5', '--baseline', str(tmp_path / 'base')])
    (run,) = (tmp_path / 'r').iterdir()
    rows = [json.loads(line) for line in (run / 'answers.jsonl').read_text().splitlines()]
    assert len(rows) == 2 and rows[0]['queries'] == ['promise'] and rows[0]['recall'] == 1.0
    config = json.loads((run / 'config.json').read_text())
    assert config['fraction'] == 0.5 and config['usage']['rewrite']['input'] == 20 and config['tokens']['rewrite'] == 24
    assert config['rewrite_prompt'] == 'rewrite'
    vs = {r['tipo']: r for r in json.loads((run / 'summary.json').read_text())['vs_baseline']}
    assert vs['todas']['n'] == 2 and vs['todas']['baseline_recall'] == 0.0 and vs['todas']['recall'] == 1.0
