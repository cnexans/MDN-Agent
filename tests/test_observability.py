import io
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.agent.tools import ToolContext
from backend.api.main import create_app
from backend.db import init_db
from backend.db.request_log import load_requests, save_request
from backend.db.requests_report import percentile, report, summarize
from backend.llm.chat import OpenAIChat
from backend.llm.pricing import cost_usd, price
from backend.log import JSONFormatter, setup_logging
from backend.observability import STAGE, RequestStats, span, trace
from backend.rag.embeddings import OpenAIEmbeddings
from backend.rag.v0_naive import NaiveRAG
from tests.test_agent import agent, route
from tests.test_api import FakeRetriever, body


def fake_openai(content='Un closure recuerda su entorno [1].', prompt_tokens=1000, completion_tokens=200,
                fail=False):
    """Cliente de OpenAI falso para chat.completions.create, con usage, finish_reason y modelo como la API."""
    def create(**kwargs):
        if fail:
            raise RuntimeError('la API no responde')
        return SimpleNamespace(
            model='gpt-6-luna-2026-11-01',
            usage=SimpleNamespace(total_tokens=prompt_tokens + completion_tokens, prompt_tokens=prompt_tokens,
                                  completion_tokens=completion_tokens),
            choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content=content))])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def luna(**kwargs) -> OpenAIChat:
    chat = OpenAIChat('gpt-6-luna', api_key='test', temperature=None)
    chat._client = fake_openai(**kwargs)
    return chat


def spans(caplog) -> list[dict]:
    return [r.span for r in caplog.records if hasattr(r, 'span')]


# --- logs JSON ---

def test_json_formatter_writes_one_line_with_trace_id_and_redacts_keys():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JSONFormatter())
    log = logging.getLogger('tests.json')
    log.addHandler(handler)
    log.propagate = False
    try:
        with trace('trace-1'), span('retrieve', STAGE):
            log.info('clave %s\nsegunda línea', 'sk-proj-abcdefghijklmnopqrstuvwxyz')
        log.info('fuera del pedido')
    finally:
        log.removeHandler(handler)
    lines = stream.getvalue().splitlines()
    assert len(lines) == 2                                       # un evento por línea, aunque haya saltos
    inside, outside = map(json.loads, lines)
    assert inside['trace_id'] == 'trace-1' and inside['span_id'] and inside['level'] == 'INFO'
    assert 'abcdefghijklmnop' not in inside['message'] and 'sk-proj***' in inside['message']
    assert 'trace_id' not in outside and outside['message'] == 'fuera del pedido'


def test_log_format_must_be_text_or_json(monkeypatch):
    monkeypatch.setenv('LOG_FORMAT', 'xml')
    with pytest.raises(ValueError, match='LOG_FORMAT'):
        setup_logging()


# --- spans ---

def test_model_span_has_gen_ai_attributes_tokens_cost_and_parent(caplog):
    caplog.set_level(logging.INFO, logger='backend.observability')
    chat = luna()
    with trace('t1', collect=True) as stats, span('generate', STAGE) as stage:
        assert chat.complete('sistema', 'pregunta') == 'Un closure recuerda su entorno [1].'
    model, node = spans(caplog)
    attrs = model['attributes']
    assert model['name'] == 'chat gpt-6-luna' and model['kind'] == 'model' and model['status'] == 'ok'
    assert model['trace_id'] == 't1' and model['parent_span_id'] == stage.span_id and model['duration_ms'] >= 0
    assert attrs['gen_ai.provider.name'] == 'openai' and attrs['gen_ai.operation.name'] == 'chat'
    assert attrs['gen_ai.request.model'] == 'gpt-6-luna' and attrs['gen_ai.response.model'] == 'gpt-6-luna-2026-11-01'
    assert attrs['gen_ai.usage.input_tokens'] == 1000 and attrs['gen_ai.usage.output_tokens'] == 200
    assert attrs['gen_ai.response.finish_reasons'] == ['stop']
    assert attrs['cost_usd'] == pytest.approx((1000 * 0.10 + 200 * 0.50) / 1e6)
    assert 'sistema' not in json.dumps(model) and 'pregunta' not in json.dumps(model)    # sin prompts
    assert node['name'] == 'generate' and node['kind'] == 'stage'
    assert set(stats.stage_ms) == {'generate'} and stats.input_tokens == 1000 and stats.output_tokens == 200
    assert stats.cost_usd == pytest.approx(0.0002)


def test_failed_model_call_emits_an_error_span(caplog):
    caplog.set_level(logging.INFO, logger='backend.observability')
    with trace('t1'), pytest.raises(RuntimeError):
        luna(fail=True).complete('s', 'u')
    [event] = spans(caplog)
    assert event['status'] == 'error' and event['error.type'] == 'RuntimeError'
    assert 'la API no responde' not in json.dumps(event)          # sin el mensaje, que podría traer datos


def test_embedding_span_counts_input_tokens(caplog):
    caplog.set_level(logging.INFO, logger='backend.observability')
    model = OpenAIEmbeddings()
    model._client = SimpleNamespace(embeddings=SimpleNamespace(create=lambda input, model: SimpleNamespace(
        usage=SimpleNamespace(total_tokens=8), data=[SimpleNamespace(embedding=[0.0, 1.0]) for _ in input])))
    with trace('t1', collect=True) as stats:
        model.embed(['¿qué es un closure?'])
    [event] = spans(caplog)
    assert event['name'] == 'embeddings text-embedding-3-small'
    assert event['attributes']['gen_ai.operation.name'] == 'embeddings'
    assert event['attributes']['gen_ai.usage.input_tokens'] == 8
    assert stats.embedding_tokens == 8 and stats.cost_usd == pytest.approx(8 * 0.02 / 1e6)


def test_spans_outside_a_request_are_debug(caplog):
    caplog.set_level(logging.DEBUG, logger='backend.observability')
    luna().complete('s', 'u')                       # como en los scripts de evaluación: sin trace
    [record] = [r for r in caplog.records if hasattr(r, 'span')]
    assert record.levelno == logging.DEBUG and 'trace_id' not in record.span


def test_agent_nodes_emit_stage_spans_with_the_request_trace(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger='backend.observability')
    db = str(tmp_path / 'tickets.db')
    init_db(db)
    a, _, _ = agent(route('documentation'), covered=False)
    with trace('t-agent', collect=True) as stats:
        out = a.answer('¿Cómo uso Web Workers?', context=ToolContext(db, 'ana', trace_id='t-agent'))
    assert out.route == 'ticket'
    assert list(stats.stage_ms) == ['classify', 'retrieve', 'generate', 'open_ticket']
    events = spans(caplog)
    assert all(e['trace_id'] == 't-agent' for e in events)    # también dentro de los nodos de LangGraph
    tool = next(e for e in events if e['kind'] == 'tool')
    node = next(e for e in events if e['name'] == 'open_ticket')
    assert tool['attributes']['gen_ai.tool.name'] == 'crear_ticket' and tool['parent_span_id'] == node['span_id']
    assert node['attributes']['ticket_id'] == out.ticket_id


# --- costo ---

def test_cost_uses_project_tariffs_and_unknown_models_have_none():
    assert cost_usd('gpt-6-luna', 1_000_000, 1_000_000) == pytest.approx(0.60)
    assert cost_usd('openai:gpt-6.1-terra', 2_000_000) == pytest.approx(2.0)
    assert cost_usd('gpt-4.1-mini-2025-04-14', 1_000_000, 0) == pytest.approx(0.40)     # snapshot con fecha
    assert cost_usd('text-embedding-3-small', 1_000_000) == pytest.approx(0.02)
    assert price('global.anthropic.claude-sonnet-4-6') is None and cost_usd('modelo-nuevo', 10, 10) is None
    stats = RequestStats()
    stats.add_model_call({'model': 'gpt-6-luna', 'operation': 'chat', 'input': 10, 'output': 1, 'cost_usd': 1e-6})
    stats.add_model_call({'model': 'otro', 'operation': 'chat', 'input': 10, 'output': 1, 'cost_usd': None})
    assert stats.cost_usd is None and stats.unpriced_models == ['otro'] and stats.input_tokens == 20


# --- registro de pedidos ---

@pytest.fixture
def api(tmp_path):
    db = str(tmp_path / 'tickets.db')
    llms = {'ok': luna(), 'falla': luna(fail=True)}
    app = create_app(rag_factories={name: (lambda llm=llm: NaiveRAG(FakeRetriever(), llm, k=2))
                                    for name, llm in [('v1_ok', llms['ok']), ('v2_falla', llms['falla'])]},
                     default_version='v1_ok', api_keys={'secreta': 'frontend'}, db_path=db)
    with TestClient(app) as client:
        yield client, db


def test_predict_writes_one_request_row_and_cost_in_state(api, caplog):
    client, db = api
    caplog.set_level(logging.INFO, logger='backend.observability')
    r = client.post('/predict', json=body(debug=True), headers={'X-API-Key': 'secreta'})
    data = r.json()
    [row] = load_requests(db)
    assert row['trace_id'] == data['trace_id'] and row['status'] == 'ok' and row['error'] is None
    assert (row['client'], row['user'], row['version'], row['route']) == ('frontend', 'ana', 'v1_ok', 'rag')
    assert set(row['stage_ms']) == {'retrieve', 'generate'} and row['latency_ms'] > 0
    assert row['usage'] == {'generation': {'input': 1000, 'cached': 0, 'output': 200, 'reasoning': 0}}
    assert (row['input_tokens'], row['output_tokens']) == (1000, 200)
    assert row['cost_usd'] == pytest.approx(0.0002) and row['created_at']
    state = data['state']
    assert state['cost_usd'] == pytest.approx(0.0002) and set(state['stage_ms']) == {'retrieve', 'generate'}
    assert state['usage'] == row['usage']['generation']                       # lo que lee evaluar.py, igual
    last = spans(caplog)[-1]                                                   # el último evento: el pedido
    assert last['kind'] == 'request' and last['trace_id'] == data['trace_id']
    assert last['attributes']['cost_usd'] == pytest.approx(0.0002) and last['attributes']['route'] == 'rag'
    assert 'secreta' not in json.dumps(spans(caplog))                         # sin la API key


def test_parallel_requests_do_not_mix_their_stats(api):
    client, db = api
    with ThreadPoolExecutor(16) as pool:      # como la evaluación: muchos pedidos a la vez en el pool de la API
        responses = list(pool.map(lambda _: client.post('/predict', json=body(), headers={'X-API-Key': 'secreta'}),
                                  range(32)))
    rows = load_requests(db)
    assert len(rows) == 32 and {r['trace_id'] for r in rows} == {r.json()['trace_id'] for r in responses}
    assert all((r['input_tokens'], r['output_tokens'], set(r['stage_ms'])) == (1000, 200, {'retrieve', 'generate'})
               for r in rows)


def test_failed_predict_is_recorded_as_error(api):
    client, db = api
    with pytest.raises(RuntimeError):
        client.post('/v2/predict', json=body(), headers={'X-API-Key': 'secreta'})
    [row] = load_requests(db)
    assert row['status'] == 'error' and row['error'] == 'RuntimeError' and row['version'] == 'v2_falla'
    assert row['route'] is None and row['cost_usd'] == 0


def test_requests_report_has_percentiles_cost_and_routes(tmp_path):
    db = str(tmp_path / 'tickets.db')
    init_db(db)
    for i, (route_, ms, cost) in enumerate([('rag', 1000, 0.001), ('rag', 3000, 0.002), ('rechazo', 500, None)]):
        save_request(db, trace_id=f't{i}', client='evaluar', user='u', version='v3', route=route_, status='ok',
                     latency_ms=ms, stage_ms={'classify': ms / 10}, usage={}, input_tokens=100, output_tokens=10,
                     cost_usd=cost)
    save_request(db, trace_id='t9', client='evaluar', user='u', version='v3', status='error', error='Timeout',
                 latency_ms=9, usage={})
    s = summarize(load_requests(db, version='v3'))
    assert s['requests'] == 4 and s['errors'] == 1 and s['routes'] == {'rag': 2, 'rechazo': 1, '-': 1}
    assert s['latency_ms']['total'] == {'n': 3, 'p50': 1000, 'p95': pytest.approx(2800)}
    assert s['latency_ms']['classify']['p50'] == 100
    assert s['cost_usd']['n'] == 2 and s['cost_usd']['unpriced'] == 1 and s['cost_usd']['total'] == pytest.approx(0.003)
    text = report(load_requests(db))
    assert 'v3: 4 pedidos (1 con error)' in text and 'classify' in text and '(1 sin tarifa)' in text
    assert percentile([], 50) is None and percentile([5], 95) == 5
