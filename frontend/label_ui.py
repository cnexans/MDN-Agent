"""Etiquetado manual de respuestas, para validar a los jueces contra veredictos humanos.

    make label-ui      (http://localhost:8505)

Toma una muestra de las respuestas de una corrida (evaluacion/resultados/<corrida>/answers.jsonl),
estratificada por tipo y con semilla fija, y muestra cada pregunta con su respuesta esperada y la respuesta
del agente. Los veredictos de los jueces no se muestran, para no sesgar el etiquetado. Cada veredicto
(correct / partial / incorrect, el mismo criterio de los jueces) y su comentario se guardan en
evaluacion/resultados/<corrida>/human_labels.jsonl. No llama a ningún modelo.
"""
import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import streamlit as st

from backend.rag.versions import DEFAULT_VERSION

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / 'evaluacion' / 'resultados'
DATASET = REPO_ROOT / 'evaluacion' / 'dataset.json'
LABELS_FILE = 'human_labels.jsonl'
VERDICTS = ['correct', 'partial', 'incorrect']
VERDICT_LABELS = {'correct': 'correcta', 'partial': 'parcialmente correcta', 'incorrect': 'incorrecta'}
SEED = 0
MIN_PER_TYPE = 3

st.set_page_config(page_title='MDN · etiquetado de respuestas', layout='wide')


def runs() -> list[str]:
    """Corridas con respuestas, de la más nueva a la más vieja."""
    return sorted((p.parent.name for p in RESULTS.glob('*/answers.jsonl')), reverse=True)


@st.cache_data
def load_answers(run: str) -> list[dict]:
    """Respuestas de la corrida que tienen veredicto de los jueces (las que fallaron no se etiquetan)."""
    rows = [json.loads(line) for line in (RESULTS / run / 'answers.jsonl').read_text(encoding='utf-8').splitlines()]
    return [r for r in rows if r.get('verdict') and r.get('answer') is not None]


@st.cache_data
def load_histories() -> dict[str, list]:
    """El history de cada pregunta del dataset que lo tiene (answers.jsonl no lo guarda)."""
    return {q['id']: q['history'] for q in json.loads(DATASET.read_text(encoding='utf-8')) if q.get('history')}


def sample(rows: list[dict], n: int, seed: int = SEED) -> list[dict]:
    """Muestra estratificada por tipo: proporcional a cada tipo, con al menos MIN_PER_TYPE de cada uno."""
    by_type = defaultdict(list)
    for r in sorted(rows, key=lambda r: r['id']):
        by_type[r['tipo']].append(r)
    rng = random.Random(seed)
    picked = []
    for tipo in sorted(by_type):
        group = by_type[tipo]
        k = min(len(group), max(MIN_PER_TYPE, round(n * len(group) / len(rows))))
        picked += rng.sample(group, k)
    rng.shuffle(picked)
    return picked


def load_labels(run: str) -> dict[str, dict]:
    path = RESULTS / run / LABELS_FILE
    if not path.exists():
        return {}
    return {(r := json.loads(line))['id']: r for line in path.read_text(encoding='utf-8').splitlines() if line.strip()}


def save_labels(run: str, labels: dict[str, dict]) -> None:
    lines = [json.dumps(labels[k], ensure_ascii=False) for k in sorted(labels)]
    (RESULTS / run / LABELS_FILE).write_text('\n'.join(lines) + '\n', encoding='utf-8')


def default_run(names: list[str]) -> int:
    """La corrida más nueva de la versión por defecto sobre todo el dataset (sin sufijo); si no hay, la primera."""
    for i, name in enumerate(names):
        if name.endswith(f'_{DEFAULT_VERSION}'):
            return i
    return 0


names = runs()
if not names:
    st.error(f'No hay corridas con answers.jsonl en {RESULTS}.')
    st.stop()

with st.sidebar:
    st.header('Muestra')
    run = st.selectbox('Corrida', names, index=default_run(names))
    size = st.number_input('Tamaño de la muestra', min_value=10, max_value=500, value=50, step=10)
    st.caption(f'Estratificada por tipo (al menos {MIN_PER_TYPE} de cada uno), semilla {SEED}. '
               f'Los veredictos se guardan en `resultados/{run}/{LABELS_FILE}`.')

items = sample(load_answers(run), int(size))
labels = load_labels(run)
histories = load_histories()
done = sum(r['id'] in labels for r in items)

if st.session_state.get('run') != run:
    st.session_state.run = run
    st.session_state.pos = next((i for i, r in enumerate(items) if r['id'] not in labels), 0)
pos = min(st.session_state.pos, len(items) - 1)

st.title('Etiquetado de respuestas')
st.progress(done / len(items), text=f'{done} de {len(items)} etiquetadas')

pos = st.selectbox(
    'Respuesta', range(len(items)), index=pos,
    format_func=lambda i: f"{'✓' if items[i]['id'] in labels else '·'} {i + 1}. {items[i]['tipo']} · {items[i]['id']}")
st.session_state.pos = pos
item = items[pos]
qid = item['id']

st.caption(f"tipo `{item['tipo']}` · idioma `{item.get('idioma')}` · ruta `{item.get('route')}` · id `{qid}`")

if qid in histories:
    with st.expander('Historial de la conversación', expanded=True):
        for m in histories[qid]:
            st.markdown(f"**{m['role']}:**")
            st.code(m['content'], language=None, wrap_lines=True)

left, right = st.columns(2)
with left:
    st.subheader('Pregunta')
    st.code(item['pregunta'], language=None, wrap_lines=True)
    st.subheader('Respuesta esperada')
    st.markdown(item['respuesta_esperada'])
with right:
    st.subheader('Respuesta del agente')
    st.markdown(item['answer'] or '_(vacía)_')
    if item.get('tool_calls'):
        with st.expander('Herramientas invocadas'):
            st.json(item['tool_calls'])

st.divider()
current = labels.get(qid, {})
verdict = st.radio('Veredicto', VERDICTS, horizontal=True, key=f'verdict-{run}-{qid}',
                   index=VERDICTS.index(current['verdict']) if current.get('verdict') in VERDICTS else None,
                   format_func=VERDICT_LABELS.get)
comment = st.text_area('Comentario', value=current.get('comment', ''), key=f'comment-{run}-{qid}')

b1, b2, b3 = st.columns([1, 1, 4])
if b1.button('← Anterior', disabled=pos == 0):
    st.session_state.pos = pos - 1
    st.rerun()
if b2.button('Guardar y seguir', type='primary', disabled=verdict is None):
    labels[qid] = {'id': qid, 'tipo': item['tipo'], 'verdict': verdict, 'comment': comment.strip(),
                   'labeled_at': datetime.now().isoformat(timespec='seconds')}
    save_labels(run, labels)
    pending = [i for i, r in enumerate(items) if r['id'] not in labels]
    st.session_state.pos = next((i for i in pending if i > pos), pending[0] if pending else pos)
    st.rerun()
b3.caption('El veredicto se compara con la respuesta esperada, con el mismo criterio que los jueces: '
           'correcta si dice lo mismo sin contradecirla ni agregar afirmaciones falsas.')
