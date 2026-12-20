import json
from types import SimpleNamespace

import pandas as pd
import pytest

from backend.llm.chat import ChatModel, OpenAIChat
from evaluacion.generacion import main as gen
from evaluacion.generacion.archivos import read_jsonl, unir, write_jsonl
from evaluacion.generacion.distractoras import CATEGORIAS, Messages, generate_distractors
from evaluacion.generacion.typos import add_typos, typo_variants
from evaluacion.generacion.preguntas import (IDIOMAS, QuestionAnswer, candidate_pairs, eligible, generate_multi,
                                             generate_single, multilingual_schema, partition)


class FakeLLM(ChatModel):
    """Devuelve una pregunta por prompt sin llamar a ninguna API; descarta los prompts con 'STUB'."""
    name = 'fake-llm'

    def __init__(self):
        self.prompts = []

    def generate(self, system, user, schema):
        self.prompts.append(user)
        self.tokens_used += 10
        if schema is Messages:   # distractoras: 3 mensajes, uno repetido y uno vacío
            return schema(messages=[f'm{len(self.prompts)}a', f'm{len(self.prompts)}a', ' ', f'm{len(self.prompts)}b'])
        langs = [f for f in schema.model_fields if f != 'answerable']
        versions = {lang: QuestionAnswer(question=f'q{len(self.prompts)}-{lang}?', answer=f'a-{lang}.') for lang in langs}
        return schema(answerable='STUB' not in user, **versions)


def make_chunks():
    """Dos documentos enlazados entre sí y uno aislado, con chunks de distintos tamaños."""
    rows = [
        # doc_id, chunk_id, text, n_tokens, edges
        ('guide/closures', 0, 'Closures capture variables.', 60, ['guide/functions']),
        ('guide/closures', 1, 'Closures in loops.', 80, ['guide/functions']),
        ('guide/closures', 2, '', 0, []),                     # vacío
        ('guide/closures', 3, 'Short.', 5, []),               # muy corto
        ('guide/functions', 0, 'Functions are objects.', 70, ['guide/closures']),
        ('guide/functions', 1, 'STUB only links.', 55, []),   # el LLM lo descarta
        ('guide/alone', 0, 'Isolated page.', 90, []),
    ]
    return pd.DataFrame([{
        'id': f'{doc}#{n:03d}', 'doc_id': doc, 'chunk_id': n, 'heading': '' if n == 0 else f'H{n}',
        'level': '' if n == 0 else 'h2', 'text': text, 'n_tokens': tokens, 'n_chars': len(text),
        'slug': doc.title(), 'title': doc.split('/')[-1], 'edges': json.dumps(edges),
    } for doc, n, text, tokens, edges in rows])


# --- selección -------------------------------------------------------------

def test_eligible_drops_empty_and_out_of_range_chunks():
    ids = eligible(make_chunks(), min_tokens=50, max_tokens=85)['id'].tolist()
    assert ids == ['guide/closures#000', 'guide/closures#001', 'guide/functions#000', 'guide/functions#001']


def test_partition_is_deterministic_and_respects_share():
    assert partition('sc-x', 0.3) == partition('sc-x', 0.3)
    assert partition('sc-x', 0.0) == 'prueba'
    assert partition('sc-x', 1.0) == 'calibracion'


def test_candidate_pairs_are_same_document_or_linked_and_unique():
    pool = eligible(make_chunks())
    pairs = list(candidate_pairs(pool, seed=1))
    keys = [frozenset((a.id, b.id)) for a, b, _ in pairs]
    assert len(keys) == len(set(keys))
    for a, b, relation in pairs:
        if relation == 'mismo_documento':
            assert a.doc_id == b.doc_id
        else:
            assert b.doc_id in json.loads(a.edges)
    assert all('guide/alone' not in (a.doc_id, b.doc_id) for a, b, _ in pairs)   # sin pares posibles


# --- generación ------------------------------------------------------------

def test_generate_single_format_and_discards():
    llm = FakeLLM()
    rows = list(generate_single(make_chunks(), llm, n=10, seed=1))
    assert len(llm.prompts) == 5                           # 5 aptos: una llamada por chunk
    assert len(rows) == 4 * len(IDIOMAS)                   # 1 descartado por el LLM; una fila por idioma
    row = rows[0]
    assert row['tipo'] == 'single_chunk' and row['id'] == f"sc-{row['chunk_ids'][0]}-{row['idioma']}"
    assert row['particion'] in ('calibracion', 'prueba')
    assert {'pregunta', 'respuesta_esperada', 'documento', 'grupo', 'idioma'} <= set(row)
    assert any('Closures capture variables.' in p for p in llm.prompts)


def test_generate_single_one_row_per_language_with_same_group_and_partition():
    rows = list(generate_single(make_chunks(), FakeLLM(), n=1, seed=1))
    assert [r['idioma'] for r in rows] == list(IDIOMAS)
    assert len({r['grupo'] for r in rows}) == 1 and len({r['particion'] for r in rows}) == 1
    assert len({tuple(r['chunk_ids']) for r in rows}) == 1
    for r in rows:   # pregunta y respuesta en el idioma de la fila
        assert r['pregunta'].endswith(f"-{r['idioma']}?") and r['respuesta_esperada'] == f"a-{r['idioma']}."


def test_generate_single_only_requested_languages():
    llm = FakeLLM()
    rows = list(generate_single(make_chunks(), llm, n=2, seed=1, idiomas=['es']))
    assert [r['idioma'] for r in rows] == ['es', 'es']
    assert 'Spanish (es)' in llm.prompts[0] and 'English' not in llm.prompts[0]


def test_multilingual_schema_has_one_field_per_language():
    assert set(multilingual_schema(['en', 'pt']).model_fields) == {'answerable', 'en', 'pt'}


def test_generate_single_respects_n_and_seed():
    first = [r['grupo'] for r in generate_single(make_chunks(), FakeLLM(), n=2, seed=3)]
    again = [r['grupo'] for r in generate_single(make_chunks(), FakeLLM(), n=2, seed=3)]
    assert len(set(first)) == 2 and first == again


def test_generate_multi_uses_two_chunks_and_skips_discarded_pairs():
    pairs = list(candidate_pairs(eligible(make_chunks()), seed=1))
    without_stub = [(a.id, b.id) for a, b, _ in pairs if 'STUB' not in a.text + b.text]
    rows = list(generate_multi(make_chunks(), FakeLLM(), n=10, seed=1, idiomas=['en']))
    assert [tuple(r['chunk_ids']) for r in rows] == without_stub
    for row in rows:
        assert row['tipo'] == 'multi_chunk' and len(row['chunk_ids']) == 2
        assert row['relacion'] in ('mismo_documento', 'enlazado')
        assert row['documento'] == row['chunk_ids'][0].split('#')[0]
        assert row['id'] == f"{row['grupo']}-en"


# --- archivos --------------------------------------------------------------

def test_write_and_read_jsonl(tmp_path):
    rows = [{'id': 'a', 'pregunta': 'ñandú?'}, {'id': 'b'}]
    assert write_jsonl(tmp_path / 'x.jsonl', iter(rows)) == 2
    assert read_jsonl(tmp_path / 'x.jsonl') == rows


def test_unir_merges_generated_and_fixed(tmp_path):
    write_jsonl(tmp_path / 'gen' / 'single_chunk.jsonl', [{'id': 'sc-1', 'tipo': 'single_chunk'}])
    write_jsonl(tmp_path / 'gen' / 'multi_chunk.jsonl', [{'id': 'mc-1', 'tipo': 'multi_chunk'}])
    (tmp_path / 'fijas.json').write_text(json.dumps([{'id': 'fd-1', 'tipo': 'fuera_de_dominio'}]))
    counts = unir(tmp_path / 'gen', tmp_path / 'fijas.json', tmp_path / 'dataset.json')
    assert counts == {'multi_chunk': 1, 'single_chunk': 1, 'fuera_de_dominio': 1}
    assert len(json.loads((tmp_path / 'dataset.json').read_text())) == 3


def test_unir_rejects_repeated_ids(tmp_path):
    write_jsonl(tmp_path / 'gen' / 'single_chunk.jsonl', [{'id': 'x', 'tipo': 'single_chunk'}])
    (tmp_path / 'fijas.json').write_text(json.dumps([{'id': 'x', 'tipo': 'fuera_de_dominio'}]))
    with pytest.raises(ValueError, match='repetidos'):
        unir(tmp_path / 'gen', tmp_path / 'fijas.json', tmp_path / 'dataset.json')


# --- CLI -------------------------------------------------------------------

def write_csv(tmp_path):
    path = tmp_path / 'chunks.csv'
    make_chunks().to_csv(path, index=False)
    return path


def cli_args(tmp_path):
    return ['--csv', str(write_csv(tmp_path)), '--generado', str(tmp_path / 'gen'),
            '--fijas', str(tmp_path / 'fijas.json'), '--dataset', str(tmp_path / 'dataset.json'),
            '--llm', 'fake']


def test_main_dry_run_does_not_call_llm_nor_write(tmp_path, monkeypatch):
    llm = FakeLLM()
    monkeypatch.setitem(gen.LLMS, 'fake', lambda: llm)
    gen.main([*cli_args(tmp_path), '--dry-run'])
    assert llm.prompts == []
    assert not (tmp_path / 'gen').exists() and not (tmp_path / 'dataset.json').exists()


def test_main_writes_jsonl_and_dataset(tmp_path, monkeypatch):
    monkeypatch.setitem(gen.LLMS, 'fake', lambda: FakeLLM())
    gen.main([*cli_args(tmp_path), '--n-single', '2', '--n-multi', '1', '--n-distractoras', '2',
              '--variantes-typo', '1'])
    langs = len(IDIOMAS)
    assert len(read_jsonl(tmp_path / 'gen' / 'single_chunk.jsonl')) == 2 * langs
    assert len(read_jsonl(tmp_path / 'gen' / 'multi_chunk.jsonl')) == 1 * langs
    assert len(read_jsonl(tmp_path / 'gen' / 'distractoras.jsonl')) == 2 * len(CATEGORIAS) * langs
    base = (3 + 2 * len(CATEGORIAS)) * langs
    assert len(read_jsonl(tmp_path / 'gen' / 'typos.jsonl')) == base
    dataset = json.loads((tmp_path / 'dataset.json').read_text())
    assert len(dataset) == 2 * base


def test_main_idiomas_option(tmp_path, monkeypatch):
    monkeypatch.setitem(gen.LLMS, 'fake', lambda: FakeLLM())
    gen.main([*cli_args(tmp_path), '--idiomas', 'pt', '--n-single', '1', '--n-multi', '1', '--n-distractoras', '1'])
    dataset = json.loads((tmp_path / 'dataset.json').read_text())
    assert {r['idioma'] for r in dataset} == {'pt'}


def test_main_regenerating_a_base_type_rebuilds_typos(tmp_path, monkeypatch):
    monkeypatch.setitem(gen.LLMS, 'fake', lambda: FakeLLM())
    gen.main([*cli_args(tmp_path), '--tipos', 'single', 'multi', '--n-single', '2', '--n-multi', '1'])
    gen.main([*cli_args(tmp_path), '--tipos', 'single', '--n-single', '1', '--seed', '7'])
    singles = {r['id'] for r in read_jsonl(tmp_path / 'gen' / 'single_chunk.jsonl')}
    multis = {r['id'] for r in read_jsonl(tmp_path / 'gen' / 'multi_chunk.jsonl')}
    assert {r['variacion_de'] for r in read_jsonl(tmp_path / 'gen' / 'typos.jsonl')} == singles | multis


def test_main_only_typos_does_not_create_llm(tmp_path, monkeypatch):
    monkeypatch.setitem(gen.LLMS, 'fake', lambda: FakeLLM())
    gen.main([*cli_args(tmp_path), '--tipos', 'single', '--n-single', '1', '--idiomas', 'en'])
    monkeypatch.setitem(gen.LLMS, 'fake', lambda: pytest.fail('no debería crear el LLM'))
    gen.main([*cli_args(tmp_path), '--tipos', 'typos', '--variantes-typo', '3'])
    assert len(read_jsonl(tmp_path / 'gen' / 'typos.jsonl')) == 3


# --- variantes con errores -------------------------------------------------

def test_add_typos_changes_letters_only():
    import random
    text = 'How does Array.prototype.map() work in 2024?'
    for seed in range(50):
        out = add_typos(text, random.Random(seed), rate=0.1)
        assert out != text
        assert [c for c in out if not c.isalpha()] == [c for c in text if not c.isalpha()]


def test_add_typos_without_letters_returns_same_text():
    import random
    assert add_typos('123 ?!', random.Random(0)) == '123 ?!'


def test_add_typos_rate_controls_amount_of_errors():
    import random
    import difflib
    text = 'What is the difference between let and const when declaring variables in a block?'
    def changed(rate):
        out = add_typos(text, random.Random(1), rate)
        return 1 - difflib.SequenceMatcher(None, text, out).ratio()
    assert changed(0.0) < changed(0.3)


def test_typo_variants_keep_answer_chunks_and_partition():
    rows = [{'id': 'sc-a', 'tipo': 'single_chunk', 'particion': 'prueba', 'pregunta': 'How do closures work?',
             'respuesta_esperada': 'r', 'chunk_ids': ['a#001']}]
    variants = list(typo_variants(rows, n=3, seed=1))
    assert [v['id'] for v in variants] == ['sc-a-typo1', 'sc-a-typo2', 'sc-a-typo3']
    for v in variants:
        assert v['pregunta'] != rows[0]['pregunta']
        assert v['variacion_de'] == 'sc-a' and v['variacion'] == 'errores_ortograficos'
        assert {k: v[k] for k in ('tipo', 'particion', 'respuesta_esperada', 'chunk_ids')} == \
               {k: rows[0][k] for k in ('tipo', 'particion', 'respuesta_esperada', 'chunk_ids')}
    assert variants == list(typo_variants(rows, n=3, seed=1))          # determinístico
    assert variants != list(typo_variants(rows, n=3, seed=2))


# --- distractoras ----------------------------------------------------------

def test_generate_distractors_one_call_per_category_and_language_dedup_and_format():
    llm = FakeLLM()
    rows = list(generate_distractors(llm, n=5, categorias=['saludos', 'offtopic'], idiomas=['en', 'es']))
    assert len(llm.prompts) == 4
    assert 'in English' in llm.prompts[0] and 'in Spanish' in llm.prompts[1]
    assert [r['pregunta'] for r in rows[:2]] == ['m1a', 'm1b']             # sin repetidos ni vacíos
    assert [r['id'] for r in rows[:4]] == ['fd-saludos-en-001', 'fd-saludos-en-002',
                                           'fd-saludos-es-001', 'fd-saludos-es-002']
    for r in rows:
        assert r['tipo'] == 'fuera_de_dominio' and r['particion'] in ('calibracion', 'prueba')
        assert r['respuesta_esperada'] == CATEGORIAS[r['categoria']][1][r['idioma']]
        assert r['grupo'] == r['id'] and 'chunk_ids' not in r


def test_distractor_expected_answers_exist_for_every_language():
    for _, expected in CATEGORIAS.values():
        assert set(expected) == set(IDIOMAS) and all(expected.values())


def test_generate_distractors_respects_n():
    rows = list(generate_distractors(FakeLLM(), n=1))
    assert len(rows) == len(CATEGORIAS) * len(IDIOMAS)


# --- modelo de chat --------------------------------------------------------

class StubParseClient:
    """Imita client.chat.completions.parse sin llamar a la API."""
    def __init__(self, parsed, refusal=None):
        self.chat = SimpleNamespace(completions=self)
        self.result = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed, refusal=refusal))],
            usage=SimpleNamespace(total_tokens=42),
        )

    def parse(self, **kwargs):
        return self.result


def test_openai_chat_returns_parsed_and_counts_tokens():
    llm = OpenAIChat()
    answer = QuestionAnswer(question='q?', answer='a.')
    llm._client = StubParseClient(answer)
    assert llm.generate('s', 'u', QuestionAnswer) == answer
    assert llm.tokens_used == 42


def test_openai_chat_raises_on_refusal():
    llm = OpenAIChat()
    llm._client = StubParseClient(None, refusal='no')
    with pytest.raises(ValueError, match='no devolvió'):
        llm.generate('s', 'u', QuestionAnswer)
