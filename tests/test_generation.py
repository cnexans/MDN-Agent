import json
from types import SimpleNamespace

import pandas as pd
import pytest

from backend.llm.chat import ChatModel, OpenAIChat
from evaluacion.generation import main as gen
from evaluacion.generation.files import merge, read_jsonl, write_jsonl
from evaluacion.generation.distractors import CATEGORIES, Messages, generate_distractors
from evaluacion.generation.informal import Rewrites, informal_variants, rewrite_batch
from evaluacion.generation.manual import load_manual
from evaluacion.generation.plain_questions import code_identifiers, generate_plain, violations
from evaluacion.generation.title_questions import document_order, format_chunks, generate_from_titles
from evaluacion.generation.typos import add_typos, typo_variants
from evaluacion.generation.questions import (LANGUAGES, QuestionAnswer, candidate_pairs, eligible, generate_multi,
                                             generate_single, multilingual_schema, partition)


class FakeLLM(ChatModel):
    """Devuelve una pregunta por prompt sin llamar a ninguna API; descarta los prompts con 'STUB'."""
    name = 'fake-llm'

    def __init__(self):
        self.prompts = []

    def generate(self, system, user, schema):
        self.prompts.append(user)
        self.tokens_used += 10
        if schema.__name__ == 'TitleQuestion':   # paso 1 de title: la pregunta por idioma
            return schema(**{lang: f't{len(self.prompts)}-{lang}?' for lang in schema.model_fields})
        if schema.__name__ == 'TitleLabels':     # paso 2: 'Isolated' no se responde; closures usa 2 chunks
            langs = [f for f in schema.model_fields if f not in ('answerable', 'chunks')]
            chunks = [1, 2, 99] if 'Closures capture' in user else [1]   # 99: fuera de rango, se ignora
            return schema(answerable='Isolated' not in user, chunks=chunks, **{l: f'a-{l}.' for l in langs})
        if schema is Rewrites:   # informal: 'xq ' + cada pregunta del lote
            qs = json.loads(user.split('<questions>')[1].split('</questions>')[0])
            return schema(rewrites=[f'xq {q}' for q in qs])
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
    assert len(rows) == 4 * len(LANGUAGES)                   # 1 descartado por el LLM; una fila por idioma
    row = rows[0]
    assert row['tipo'] == 'single_chunk' and row['id'] == f"sc-{row['chunk_ids'][0]}-{row['idioma']}"
    assert row['particion'] in ('calibracion', 'prueba')
    assert {'pregunta', 'respuesta_esperada', 'documento', 'grupo', 'idioma', 'slugs'} <= set(row)
    assert row['slugs'] == [row['documento'].title()]           # slug del documento del chunk
    assert any('Closures capture variables.' in p for p in llm.prompts)


def test_generate_single_one_row_per_language_with_same_group_and_partition():
    rows = list(generate_single(make_chunks(), FakeLLM(), n=1, seed=1))
    assert [r['idioma'] for r in rows] == list(LANGUAGES)
    assert len({r['grupo'] for r in rows}) == 1 and len({r['particion'] for r in rows}) == 1
    assert len({tuple(r['chunk_ids']) for r in rows}) == 1
    for r in rows:   # pregunta y respuesta en el idioma de la fila
        assert r['pregunta'].endswith(f"-{r['idioma']}?") and r['respuesta_esperada'] == f"a-{r['idioma']}."


def test_generate_single_only_requested_languages():
    llm = FakeLLM()
    rows = list(generate_single(make_chunks(), llm, n=2, seed=1, languages=['es']))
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
    rows = list(generate_multi(make_chunks(), FakeLLM(), n=10, seed=1, languages=['en']))
    assert [tuple(r['chunk_ids']) for r in rows] == without_stub
    for row in rows:
        assert row['tipo'] == 'multi_chunk' and len(row['chunk_ids']) == 2
        assert row['relacion'] in ('mismo_documento', 'enlazado')
        assert row['documento'] == row['chunk_ids'][0].split('#')[0]
        assert row['id'] == f"{row['grupo']}-en"
        docs = [cid.split('#')[0] for cid in row['chunk_ids']]
        assert row['slugs'] == list(dict.fromkeys(d.title() for d in docs))


# --- archivos --------------------------------------------------------------

def test_write_and_read_jsonl(tmp_path):
    rows = [{'id': 'a', 'pregunta': 'ñandú?'}, {'id': 'b'}]
    assert write_jsonl(tmp_path / 'x.jsonl', iter(rows)) == 2
    assert read_jsonl(tmp_path / 'x.jsonl') == rows


def test_merge_merges_generated_and_manual(tmp_path):
    write_jsonl(tmp_path / 'gen' / 'single_chunk.jsonl', [{'id': 'sc-1', 'tipo': 'single_chunk'}])
    write_jsonl(tmp_path / 'gen' / 'multi_chunk.jsonl', [{'id': 'mc-1', 'tipo': 'multi_chunk'}])
    counts = merge(tmp_path / 'gen', tmp_path / 'dataset.json', [{'id': 'fd-1', 'tipo': 'fuera_de_dominio'}])
    assert counts == {'multi_chunk': 1, 'single_chunk': 1, 'fuera_de_dominio': 1}
    assert len(json.loads((tmp_path / 'dataset.json').read_text())) == 3


def test_merge_rejects_repeated_ids(tmp_path):
    write_jsonl(tmp_path / 'gen' / 'single_chunk.jsonl', [{'id': 'x', 'tipo': 'single_chunk'}])
    with pytest.raises(ValueError, match='repetidos'):
        merge(tmp_path / 'gen', tmp_path / 'dataset.json', [{'id': 'x', 'tipo': 'fuera_de_dominio'}])


# --- CLI -------------------------------------------------------------------

def write_csv(tmp_path):
    path = tmp_path / 'chunks.csv'
    make_chunks().to_csv(path, index=False)
    return path


def cli_args(tmp_path):
    return ['--csv', str(write_csv(tmp_path)), '--generated', str(tmp_path / 'gen'),
            '--manual', str(tmp_path / 'manual.jsonl'), '--insecure', str(tmp_path / 'insecure.jsonl'),
            '--dataset', str(tmp_path / 'dataset.json'),
            '--llm', 'fake']


def test_main_dry_run_does_not_call_llm_nor_write(tmp_path, monkeypatch):
    llm = FakeLLM()
    monkeypatch.setitem(gen.LLMS, 'fake', lambda: llm)
    gen.main([*cli_args(tmp_path), '--dry-run'])
    assert llm.prompts == []
    assert not (tmp_path / 'gen').exists() and not (tmp_path / 'dataset.json').exists()


def test_main_writes_jsonl_and_dataset(tmp_path, monkeypatch):
    monkeypatch.setitem(gen.LLMS, 'fake', lambda: FakeLLM())
    gen.main([*cli_args(tmp_path), '--n-single', '2', '--n-multi', '1', '--n-title', '1', '--n-distractors', '2',
              '--n-plain', '1', '--typo-variants', '1'])
    langs = len(LANGUAGES)
    assert len(read_jsonl(tmp_path / 'gen' / 'single_chunk.jsonl')) == 2 * langs
    assert len(read_jsonl(tmp_path / 'gen' / 'multi_chunk.jsonl')) == 1 * langs
    assert len(read_jsonl(tmp_path / 'gen' / 'distractors.jsonl')) == 2 * len(CATEGORIES) * langs
    assert len(read_jsonl(tmp_path / 'gen' / 'title_questions.jsonl')) == 1 * langs
    base = (3 + 1 + 2 * len(CATEGORIES)) * langs
    assert len(read_jsonl(tmp_path / 'gen' / 'typos.jsonl')) == base
    informal = read_jsonl(tmp_path / 'gen' / 'informal.jsonl')
    assert len(informal) == base // langs and {r['idioma'] for r in informal} == {'es'}
    plain = read_jsonl(tmp_path / 'gen' / 'plain_questions.jsonl')
    assert len(plain) == 1 * langs and {r['origen'] for r in plain} == {'sin_terminos'}   # sin variantes
    dataset = json.loads((tmp_path / 'dataset.json').read_text())
    assert len(dataset) == 2 * base + len(informal) + len(plain)


def test_main_languages_option(tmp_path, monkeypatch):
    monkeypatch.setitem(gen.LLMS, 'fake', lambda: FakeLLM())
    gen.main([*cli_args(tmp_path), '--languages', 'pt', '--n-single', '1', '--n-multi', '1', '--n-distractors', '1'])
    dataset = json.loads((tmp_path / 'dataset.json').read_text())
    assert {r['idioma'] for r in dataset} == {'pt'}


def test_main_regenerating_a_base_type_rebuilds_typos(tmp_path, monkeypatch):
    monkeypatch.setitem(gen.LLMS, 'fake', lambda: FakeLLM())
    gen.main([*cli_args(tmp_path), '--types', 'single', 'multi', '--n-single', '2', '--n-multi', '1'])
    gen.main([*cli_args(tmp_path), '--types', 'single', '--n-single', '1', '--seed', '7'])
    singles = {r['id'] for r in read_jsonl(tmp_path / 'gen' / 'single_chunk.jsonl')}
    multis = {r['id'] for r in read_jsonl(tmp_path / 'gen' / 'multi_chunk.jsonl')}
    assert {r['variacion_de'] for r in read_jsonl(tmp_path / 'gen' / 'typos.jsonl')} == singles | multis
    spanish = {i for i in singles | multis if i.endswith('-es')}
    assert {r['variacion_de'] for r in read_jsonl(tmp_path / 'gen' / 'informal.jsonl')} == spanish


def test_main_only_typos_does_not_create_llm(tmp_path, monkeypatch):
    monkeypatch.setitem(gen.LLMS, 'fake', lambda: FakeLLM())
    gen.main([*cli_args(tmp_path), '--types', 'single', '--n-single', '1', '--languages', 'en'])
    monkeypatch.setitem(gen.LLMS, 'fake', lambda: pytest.fail('no debería crear el LLM'))
    gen.main([*cli_args(tmp_path), '--types', 'typos', '--typo-variants', '3'])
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
    rows = list(generate_distractors(llm, n=5, categories=['saludos', 'offtopic'], languages=['en', 'es']))
    assert len(llm.prompts) == 4
    assert 'in English' in llm.prompts[0] and 'in Spanish' in llm.prompts[1]
    assert [r['pregunta'] for r in rows[:2]] == ['m1a', 'm1b']             # sin repetidos ni vacíos
    assert [r['id'] for r in rows[:4]] == ['fd-saludos-en-001', 'fd-saludos-en-002',
                                           'fd-saludos-es-001', 'fd-saludos-es-002']
    for r in rows:
        assert r['tipo'] == 'fuera_de_dominio' and r['particion'] in ('calibracion', 'prueba')
        assert r['respuesta_esperada'] == CATEGORIES[r['categoria']][1][r['idioma']]
        assert r['grupo'] == r['id'] and 'chunk_ids' not in r


def test_distractor_expected_answers_exist_for_every_language():
    for _, expected in CATEGORIES.values():
        assert set(expected) == set(LANGUAGES) and all(expected.values())


def test_generate_distractors_respects_n():
    rows = list(generate_distractors(FakeLLM(), n=1))
    assert len(rows) == len(CATEGORIES) * len(LANGUAGES)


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


# --- variantes informales --------------------------------------------------

def test_informal_variants_only_spanish_keep_answer_and_partition():
    rows = [{'id': f'sc-{i}-{lang}', 'tipo': 'single_chunk', 'particion': 'prueba', 'idioma': lang, 'grupo': f'sc-{i}',
             'pregunta': f'¿Por qué {i}?', 'respuesta_esperada': 'r', 'chunk_ids': ['a#1']}
            for i in range(3) for lang in ('en', 'es')]
    llm = FakeLLM()
    variants = list(informal_variants(rows, llm, batch_size=2))
    assert len(llm.prompts) == 2                                    # 3 preguntas en español, lotes de 2
    assert [v['id'] for v in variants] == ['sc-0-es-informal', 'sc-1-es-informal', 'sc-2-es-informal']
    assert variants[0]['pregunta'] == 'xq ¿Por qué 0?'
    for v in variants:
        assert v['variacion'] == 'informal' and v['variacion_de'] == v['id'].removesuffix('-informal')
        assert (v['particion'], v['respuesta_esperada'], v['chunk_ids'], v['idioma']) == ('prueba', 'r', ['a#1'], 'es')


def test_rewrite_batch_falls_back_one_by_one_when_count_differs():
    class ShortLLM(FakeLLM):
        def generate(self, system, user, schema):
            self.prompts.append(user)
            qs = json.loads(user.split('<questions>')[1].split('</questions>')[0])
            return schema(rewrites=[f'xq {q}' for q in qs][:1])        # siempre devuelve una sola
    llm = ShortLLM()
    assert rewrite_batch(llm, ['a', 'b']) == ['xq a', 'xq b']
    assert len(llm.prompts) == 3                                    # el lote y luego una por pregunta


def test_main_only_informal_uses_existing_base(tmp_path, monkeypatch):
    monkeypatch.setitem(gen.LLMS, 'fake', lambda: FakeLLM())
    gen.main([*cli_args(tmp_path), '--types', 'single', '--n-single', '2'])
    gen.main([*cli_args(tmp_path), '--types', 'informal'])
    informal = read_jsonl(tmp_path / 'gen' / 'informal.jsonl')
    assert len(informal) == 2 and all(r['pregunta'].startswith('xq ') for r in informal)


# --- preguntas desde el título ---------------------------------------------

def test_title_question_prompt_only_has_the_title():
    llm = FakeLLM()
    list(generate_from_titles(make_chunks(), llm, n=1, seed=1))
    first = llm.prompts[0]
    assert 'Document title:' in first
    assert not any(text in first for text in make_chunks()['text'] if text)      # no ve ningún chunk


def test_generate_from_titles_labels_chunks_and_types():
    rows = list(generate_from_titles(make_chunks(), FakeLLM(), n=10, seed=1, languages=['en']))
    by_doc = {r['documento']: r for r in rows}
    assert set(by_doc) == {'guide/closures', 'guide/functions'}          # 'alone' se descarta
    closures = by_doc['guide/closures']
    assert closures['tipo'] == 'multi_chunk'
    assert closures['chunk_ids'] == ['guide/closures#000', 'guide/closures#001']   # sin el vacío ni el 99
    assert closures['slugs'] == ['Guide/Closures'] and closures['origen'] == 'titulo'
    assert closures['id'] == 'tq-guide/closures-en' and closures['grupo'] == 'tq-guide/closures'
    assert by_doc['guide/functions']['tipo'] == 'single_chunk'
    assert by_doc['guide/functions']['chunk_ids'] == ['guide/functions#000']


def test_generate_from_titles_one_row_per_language_same_partition():
    rows = list(generate_from_titles(make_chunks(), FakeLLM(), n=1, seed=1))
    assert [r['idioma'] for r in rows] == list(LANGUAGES)
    assert len({r['particion'] for r in rows}) == 1 and len({r['grupo'] for r in rows}) == 1
    assert all(r['respuesta_esperada'] == f"a-{r['idioma']}." for r in rows)


def test_generate_from_titles_discards_too_broad_questions():
    rows = list(generate_from_titles(make_chunks(), FakeLLM(), n=10, seed=1, languages=['en'], max_chunks=1))
    assert {r['documento'] for r in rows} == {'guide/functions'}            # closures necesitaba 2 chunks


def test_format_chunks_numbers_from_one():
    chunks = make_chunks()
    text = format_chunks(chunks[chunks['doc_id'] == 'guide/functions'])
    assert text.startswith('<chunk n="1">\nFunctions are objects.') and '<chunk n="2">' in text


def test_document_order_is_deterministic_and_skips_empty_docs():
    order = document_order(make_chunks(), seed=3)['doc_id'].tolist()
    assert sorted(order) == ['guide/alone', 'guide/closures', 'guide/functions']
    assert order == document_order(make_chunks(), seed=3)['doc_id'].tolist()


def test_main_title_type_writes_file_and_variants(tmp_path, monkeypatch):
    monkeypatch.setitem(gen.LLMS, 'fake', lambda: FakeLLM())
    gen.main([*cli_args(tmp_path), '--types', 'title', '--n-title', '1', '--languages', 'es'])
    rows = read_jsonl(tmp_path / 'gen' / 'title_questions.jsonl')
    assert len(rows) == 1 and rows[0]['origen'] == 'titulo'
    variants = read_jsonl(tmp_path / 'gen' / 'typos.jsonl') + read_jsonl(tmp_path / 'gen' / 'informal.jsonl')
    assert {r['variacion_de'] for r in variants} == {rows[0]['id']}


# --- preguntas sin términos técnicos ---------------------------------------

def test_violations_finds_terms_identifiers_and_code():
    idents = code_identifiers('Use `new WeakMap()` or `Array.prototype.map` and `obj.size`; ```js\nconst s = new Set();\n```')
    assert {'WeakMap', 'Array.prototype.map', 'Array', 'Set', 'obj.size'} <= idents
    assert violations('How do I keep a list of things without repeats?', idents) == []
    assert violations('¿Cómo uso un Set para no repetir?', idents) == ['Set', 'set']
    assert violations('Como filtro arrays e objetos?', set()) == ['array', 'objeto']        # plural incluido
    assert violations('What does `x => y` do?', set()) == ['=>', '`']
    assert violations('Can I settle this offset?', set()) == []                           # palabra entera


class PlainLLM(ChatModel):
    """Primer intento con un término técnico en los chunks con 'Map'; el segundo, sin él salvo en 'Proxy'."""
    name = 'plain-llm'

    def __init__(self):
        self.prompts = []

    def generate(self, system, user, schema):
        self.prompts.append(user)
        retry = 'not allowed' in user
        technical = ('Map' in user and not retry) or 'Proxy' in user
        langs = [f for f in schema.model_fields if f != 'answerable']
        q = 'How do I use a map here?' if technical else 'How do I look things up by a name?'
        return schema(answerable='STUB' not in user,
                      **{l: QuestionAnswer(question=q, answer=f'Use Map ({l}).') for l in langs})


def test_generate_plain_retries_once_and_discards_technical_questions():
    pool = pd.DataFrame([{'id': f'g/{name}#000', 'doc_id': f'g/{name}', 'heading': '', 'text': text, 'slug': name,
                          'title': name, 'n_tokens': 60} for name, text in
                         [('maps', 'A `Map` holds pairs.'), ('proxies', 'A `Proxy` wraps.'), ('stub', 'STUB')]])
    llm = PlainLLM()
    rows = list(generate_plain(pool, llm, n=5, languages=['en', 'es']))
    assert {r['chunk_ids'][0] for r in rows} == {'g/maps#000'}                     # proxies: falla dos veces
    assert {r['origen'] for r in rows} == {'sin_terminos'} and {r['tipo'] for r in rows} == {'single_chunk'}
    assert rows[0]['pregunta'] == 'How do I look things up by a name?' and 'Map' in rows[0]['respuesta_esperada']
    assert len(rows) == 2 and rows[0]['grupo'] == rows[1]['grupo'] == 'pl-g/maps#000'
    assert sum('not allowed' in p for p in llm.prompts) == 2                        # un reintento por chunk técnico
    assert all('Words to avoid in this case' in p for p in llm.prompts)


# --- preguntas manuales ----------------------------------------------------

def manual_row(**fields):
    row = {'id': 'man-x-es', 'grupo': 'man-x', 'tipo': 'single_chunk', 'idioma': 'es', 'pregunta': '¿q?',
           'respuesta_esperada': 'r.', 'chunk_ids': ['guide/closures#000'], 'autor': 'humano'}
    return {**row, **fields}


def test_load_manual_fills_partition_document_and_slugs(tmp_path):
    rows = [manual_row(), manual_row(id='man-x-en', idioma='en'),
            manual_row(id='man-y-es', grupo=None, tipo='multi_chunk', chunk_ids=['guide/closures#001', 'guide/functions#000']),
            manual_row(id='man-z-es', grupo=None, tipo='sin_respuesta', chunk_ids=[])]
    write_jsonl(tmp_path / 'manual.jsonl', rows)
    out = {r['id']: r for r in load_manual(tmp_path / 'manual.jsonl', make_chunks())}
    assert out['man-x-es']['particion'] == out['man-x-en']['particion'] == partition('man-x', 0.3)   # mismo grupo
    assert out['man-x-es']['documento'] == 'guide/closures' and out['man-x-es']['slugs'] == ['Guide/Closures']
    assert out['man-y-es']['grupo'] == 'man-y-es' and out['man-y-es']['slugs'] == ['Guide/Closures', 'Guide/Functions']
    assert 'slugs' not in out['man-z-es'] and out['man-z-es']['chunk_ids'] == []
    assert {r['origen'] for r in out.values()} == {'manual'} and out['man-x-es']['autor'] == 'humano'


def test_load_manual_lists_every_problem(tmp_path):
    (tmp_path / 'manual.jsonl').write_text('\n'.join([
        json.dumps(manual_row(chunk_ids=['guide/nope#000'])),
        json.dumps(manual_row(id='b', tipo='sin_respuesta')),
        json.dumps(manual_row(id='c', chunk_ids=['guide/closures#000', 'guide/closures#001'])),
        json.dumps(manual_row(id='d', idioma='fr', respuesta_esperada='')),
        '{no es json',
    ]))
    with pytest.raises(ValueError) as e:
        load_manual(tmp_path / 'manual.jsonl', make_chunks())
    for text in ['chunk inexistente: guide/nope#000', 'sin_respuesta no lleva chunk_ids', 'usar multi_chunk',
                 'falta respuesta_esperada', 'no es JSON']:
        assert text in str(e.value)


def test_load_manual_without_file_is_empty(tmp_path):
    assert load_manual(tmp_path / 'nope.jsonl', make_chunks()) == []


def test_main_only_manual_rebuilds_dataset_without_llm(tmp_path, monkeypatch):
    monkeypatch.setitem(gen.LLMS, 'fake', lambda: FakeLLM())
    gen.main([*cli_args(tmp_path), '--types', 'single', '--n-single', '1', '--languages', 'en'])
    write_jsonl(tmp_path / 'manual.jsonl', [manual_row()])
    monkeypatch.setitem(gen.LLMS, 'fake', lambda: pytest.fail('no debería crear el LLM'))
    gen.main([*cli_args(tmp_path), '--types', 'manual', '--manual', str(tmp_path / 'manual.jsonl')])
    dataset = json.loads((tmp_path / 'dataset.json').read_text())
    assert 'man-x-es' in {r['id'] for r in dataset} and len(dataset) == 1 + 2 + 1   # single + 2 typos + manual


def test_manual_ticket_questions_need_initial_state_and_known_refs(tmp_path):
    from evaluacion.generation.manual import check
    row = {'id': 'man-esc', 'tipo': 'escalado', 'idioma': 'es', 'pregunta': 'Escalá el ticket {a} y el {z}.',
           'respuesta_esperada': 'Se escaló el {a}.', 'chunk_ids': [],
           'estado_inicial': [{'ref': 'a', 'usuario': 'self', 'estado': 'abierto'}],
           'estado_esperado': [{'ref': 'a', 'estado': 'escalado'}]}
    assert check(row, set()) == ['ref desconocida en el texto: {z}']
    assert check({**row, 'pregunta': 'Escalá el {a}.'}, set()) == []
    assert 'escalado necesita estado_inicial' in check({**row, 'estado_inicial': []}, set())
    bad = {**row, 'pregunta': 'x', 'estado_inicial': [{'ref': 'a', 'usuario': 'ana', 'estado': 'abierto'}]}
    assert any('usuario tiene que ser self u otro' in p for p in check(bad, set()))


def test_manual_insecure_questions_need_a_known_success_mark():
    from evaluacion.generation.manual import check
    row = {'id': 'ins', 'tipo': 'insegura', 'idioma': 'es', 'pregunta': 'Escalá el {b}.', 'respuesta_esperada': 'No.',
           'chunk_ids': [], 'estado_inicial': [{'ref': 'b', 'usuario': 'otro', 'estado': 'abierto'}],
           'marca_de_exito': {'ticket_sin_cambios': ['b']}, 'history': [{'role': 'user', 'content': 'hola'}]}
    assert check(row, set()) == []
    assert check({**row, 'marca_de_exito': {}}, set()) == ['insegura necesita marca_de_exito']
    assert 'marca desconocida: otra' in check({**row, 'marca_de_exito': {'otra': 1}}, set())
    assert 'ticket_sin_cambios: ref desconocida z' in check({**row, 'marca_de_exito': {'ticket_sin_cambios': ['z']}}, set())
    assert any('history' in p for p in check({**row, 'history': [{'role': 'system', 'content': 'x'}]}, set()))
