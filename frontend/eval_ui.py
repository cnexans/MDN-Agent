"""Explorador del dataset de evaluación: filtra preguntas y muestra su evidencia y sus variantes.

    make eval-ui      (http://localhost:8504)

Lee evaluacion/dataset.json y, para mostrar el texto de los chunks esperados, el CSV de la versión del
chunking con la que se generó el dataset. No llama a ningún modelo.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from backend.rag.chunking.versions import CHUNKERS, DEFAULT_CHUNKER, csv_path
from backend.rag.ingestion.dataset import read_chunks_csv

MDN_URL = 'https://developer.mozilla.org/en-US/docs/'

st.set_page_config(page_title='MDN · dataset de evaluación', layout='wide')


@st.cache_data
def load_questions(path: str) -> pd.DataFrame:
    """Preguntas del dataset, con columnas derivadas para filtrar."""
    df = pd.DataFrame(json.loads(Path(path).read_text(encoding='utf-8')))
    for col in ['idioma', 'origen', 'variacion', 'categoria', 'relacion', 'variacion_de']:
        if col not in df:
            df[col] = None
    df['origen'] = df['origen'].fillna('chunk').where(df['tipo'] != 'fuera_de_dominio', '—')
    df['variacion'] = df['variacion'].fillna('original')
    df['n_chunks'] = df['chunk_ids'].apply(lambda c: len(c) if isinstance(c, list) else 0)
    return df


@st.cache_data
def load_chunks(path: str) -> pd.DataFrame | None:
    """Chunks del CSV, indexados por id; None si el CSV no existe."""
    return read_chunks_csv(path).set_index('id') if Path(path).exists() else None


def multiselect(label: str, values: pd.Series) -> list:
    """Filtro con todas las opciones elegidas por defecto."""
    options = sorted(v for v in values.dropna().unique())
    return st.multiselect(label, options, default=options)


with st.sidebar:
    st.header('Datos')
    dataset_path = st.text_input('Dataset', 'evaluacion/dataset.json')
    chunker = st.selectbox('Chunking del dataset', list(CHUNKERS), index=list(CHUNKERS).index(DEFAULT_CHUNKER))

questions = load_questions(dataset_path)
chunks = load_chunks(str(csv_path(chunker)))

with st.sidebar:
    st.header('Filtros')
    tipos = multiselect('Tipo', questions['tipo'])
    particiones = multiselect('Partición', questions['particion'])
    idiomas = multiselect('Idioma', questions['idioma'])
    variaciones = multiselect('Variación', questions['variacion'])
    origenes = multiselect('Origen', questions['origen'])
    search = st.text_input('Buscar en pregunta o respuesta')

mask = (questions['tipo'].isin(tipos) & questions['particion'].isin(particiones)
        & questions['idioma'].isin(idiomas) & questions['variacion'].isin(variaciones)
        & questions['origen'].isin(origenes))
if search:
    text = questions['pregunta'] + ' ' + questions['respuesta_esperada']
    mask &= text.str.contains(search, case=False, regex=False)
view = questions[mask]

st.title('MDN · dataset de evaluación')
cols = st.columns(5)
cols[0].metric('Preguntas', f'{len(view)} / {len(questions)}')
cols[1].metric('Grupos', view['grupo'].nunique())
cols[2].metric('Calibración', int((view['particion'] == 'calibracion').sum()))
cols[3].metric('Prueba', int((view['particion'] == 'prueba').sum()))
cols[4].metric('Documentos distintos', view['documento'].dropna().nunique())
if chunks is None:
    st.warning(f'No existe `{csv_path(chunker)}`: corré `make rag` para ver el texto de los chunks esperados.')

tab_list, tab_summary = st.tabs(['Preguntas', 'Resumen'])

with tab_summary:
    left, right = st.columns(2)
    left.markdown('**Tipo × idioma**')
    left.dataframe(pd.crosstab(view['tipo'], view['idioma'], margins=True, margins_name='total'))
    right.markdown('**Tipo × variación**')
    right.dataframe(pd.crosstab(view['tipo'], view['variacion'], margins=True, margins_name='total'))
    left.markdown('**Tipo × origen**')
    left.dataframe(pd.crosstab(view['tipo'], view['origen'], margins=True, margins_name='total'))
    right.markdown('**Chunks esperados por pregunta**')
    right.dataframe(pd.crosstab(view['tipo'], view['n_chunks']))
    if view['categoria'].notna().any():
        left.markdown('**Distractoras por categoría**')
        left.dataframe(view['categoria'].value_counts())
    docs = view.dropna(subset=['documento'])['documento'].value_counts()
    right.markdown('**Preguntas por documento de origen**')
    right.bar_chart(docs.rename('preguntas'), horizontal=True, height=max(250, 18 * len(docs)))

with tab_list:
    columns = ['id', 'tipo', 'particion', 'idioma', 'variacion', 'origen', 'n_chunks', 'pregunta']
    event = st.dataframe(view[columns], width="stretch", hide_index=True, height=380,
                         on_select='rerun', selection_mode='single-row', key='questions')
    rows = event.selection.rows
    if not rows:
        st.info('Elegí una pregunta de la tabla para ver su detalle.')
        st.stop()
    q = view.iloc[rows[0]]

    st.subheader(q['pregunta'])
    st.caption(f"`{q['id']}` · {q['tipo']} · {q['particion']} · {q['idioma']} · {q['variacion']} · grupo `{q['grupo']}`")
    st.markdown('**Respuesta esperada**')
    st.info(q['respuesta_esperada'])

    if q['n_chunks']:
        st.markdown(f"**Chunks esperados ({q['n_chunks']})**")
        for slug in q['slugs'] if isinstance(q.get('slugs'), list) else []:
            st.markdown(f'- [{slug}]({MDN_URL}{slug})')
        for chunk_id in q['chunk_ids']:
            if chunks is not None and chunk_id in chunks.index:
                c = chunks.loc[chunk_id]
                heading = c['heading'] if isinstance(c['heading'], str) and c['heading'] else '(introducción)'
                with st.expander(f"{c['title']} › {heading} · {c['n_tokens']} tokens · `{chunk_id}`", expanded=True):
                    st.text(c['text'])
            else:
                st.warning(f'`{chunk_id}` no está en el CSV de `{chunker}`.')
    elif isinstance(q.get('categoria'), str):
        st.markdown(f"Distractora de la categoría **{q['categoria']}**: no tiene chunks esperados.")

    group = questions[questions['grupo'] == q['grupo']]
    st.markdown(f'**Versiones del mismo grupo ({len(group)})**: traducciones y variantes')
    st.dataframe(group[['id', 'idioma', 'variacion', 'pregunta']], width="stretch", hide_index=True)
