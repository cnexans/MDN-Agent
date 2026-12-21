"""Explorador del corpus de MDN y de sus chunks, para cada versión del chunking. No llama a ningún modelo.

    make corpus-ui      (http://localhost:8503)

Corre el pipeline de chunks en memoria (load_dataset -> enrich_dataset -> chunking -> tokens) sobre los
archivos de files/, así que muestra lo que generaría la versión elegida aunque todavía no se haya ingestado.
"""
import json

import pandas as pd
import streamlit as st

from backend.rag.chunking.versions import CHUNKERS, DEFAULT_CHUNKER, csv_path
from backend.rag.ingestion.dataset import add_token_counts, enrich_dataset, load_dataset, to_csv_frame
from backend.rag.ingestion.main import DEFAULT_PATTERN
from backend.rag.ingestion.metrics import chunk_metrics, tiktoken_counter

MDN_URL = 'https://developer.mozilla.org/en-US/docs/'
TOKEN_LIMIT = 8191   # entrada máxima de text-embedding-3-small

st.set_page_config(page_title='MDN · corpus y chunks', layout='wide')


@st.cache_data(show_spinner='Cargando documentos…')
def documents(pattern: str) -> pd.DataFrame:
    """Documentos del corpus con sus links."""
    return load_dataset(pattern).pipe(enrich_dataset)


@st.cache_data(show_spinner='Generando chunks…')
def chunks_for(pattern: str, chunker: str) -> pd.DataFrame:
    """Chunks de todo el corpus con la versión de chunking dada, con las columnas del CSV."""
    return (documents(pattern).pipe(CHUNKERS[chunker])
            .pipe(add_token_counts, tiktoken_counter()).pipe(to_csv_frame))


with st.sidebar:
    st.header('Pipeline')
    chunker = st.selectbox('Versión del chunking', list(CHUNKERS), index=list(CHUNKERS).index(DEFAULT_CHUNKER))
    pattern = st.text_input('Archivos del corpus', DEFAULT_PATTERN)
    st.caption(CHUNKERS[chunker].__module__)
    ingested = csv_path(chunker)
    st.caption(f'CSV de la versión: `{ingested}`' + ('' if ingested.exists() else ' (no generado todavía)'))

docs = documents(pattern)
chunks = chunks_for(pattern, chunker)
if docs.empty:
    st.warning(f'No hay documentos para `{pattern}`.')
    st.stop()

per_doc = chunks.groupby('doc_id').agg(chunks=('id', 'size'), tokens=('n_tokens', 'sum'), max_tokens=('n_tokens', 'max'))
table = docs[['title', 'slug', 'page_type']].join(per_doc).fillna({'chunks': 0, 'tokens': 0, 'max_tokens': 0})
table['links_internos'] = docs['edges'].apply(len)

st.title(f'MDN · corpus y chunks · `{chunker}`')
tab_corpus, tab_doc = st.tabs(['Corpus', 'Documento'])

with tab_corpus:
    metrics = chunk_metrics(chunks, TOKEN_LIMIT)
    cols = st.columns(5)
    cols[0].metric('Documentos', len(docs))
    cols[1].metric('Chunks', len(chunks))
    cols[2].metric('Tokens', f"{int(chunks['n_tokens'].sum()):,}")
    cols[3].metric('Tokens por chunk (p50)', f"{chunks['n_tokens'].median():.0f}")
    cols[4].metric(f'Chunks > {TOKEN_LIMIT} tokens', int((chunks['n_tokens'] > TOKEN_LIMIT).sum()))

    st.subheader('Tokens por chunk')
    bins = [0, 50, 100, 200, 400, 800, 1600, 3200, 6400, float('inf')]
    labels = [f'{a}–{b}' if b != float('inf') else f'≥{a}' for a, b in zip(bins, bins[1:])]
    hist = pd.cut(chunks['n_tokens'], bins=bins, labels=labels, right=False).value_counts().reindex(labels)
    st.bar_chart(hist.rename('chunks'), x_label='tokens', y_label='chunks')
    with st.expander('Métricas del pipeline'):
        st.json(metrics)

    st.subheader('Documentos')
    st.dataframe(table.sort_values('tokens', ascending=False), width="stretch",
                 column_config={'slug': st.column_config.TextColumn('slug'),
                                'tokens': st.column_config.NumberColumn(format='%d')})

with tab_doc:
    options = table.sort_values('title').index.tolist()
    doc_id = st.selectbox('Documento', options, format_func=lambda i: f"{docs.at[i, 'title']}  ·  {i}")
    doc = docs.loc[doc_id]
    doc_chunks = chunks[chunks['doc_id'] == doc_id].sort_values('chunk_id')

    st.markdown(f"### {doc['title']}\n[{MDN_URL}{doc['slug']}]({MDN_URL}{doc['slug']}) · `{doc['page_type']}` · "
                f"`{doc['file']}`")
    cols = st.columns(3)
    cols[0].metric('Chunks', len(doc_chunks))
    cols[1].metric('Tokens', int(doc_chunks['n_tokens'].sum()))
    cols[2].metric('Documentos enlazados del corpus', len(doc['edges']))

    left, right = st.columns([3, 2])
    with left:
        st.subheader('Chunks')
        for c in doc_chunks.itertuples():
            title = c.heading if isinstance(c.heading, str) and c.heading else '(introducción)'
            level = c.level if isinstance(c.level, str) and c.level else 'intro'
            with st.expander(f'#{c.chunk_id:03d} · {level} · {title} · {c.n_tokens} tokens'):
                st.caption(f'id `{c.id}` · {c.n_chars} caracteres')
                st.text(c.text)
    with right:
        st.subheader('Documento original')
        with st.expander('Markdown', expanded=False):
            st.code(doc['document'], language='markdown')
        st.subheader('Enlaces')
        linked = [docs.at[i, 'title'] + f'  ·  {i}' for i in doc['edges']]
        st.markdown('**A otros documentos del corpus**')
        st.write(linked or '—')
        with st.expander(f"Links internos ({len(doc['internal_links'] or [])}) y externos "
                         f"({len(doc['external_links'] or [])})"):
            st.json({'internal_links': doc['internal_links'], 'external_links': doc['external_links']})
        with st.expander('Frontmatter'):
            st.code(json.dumps(doc['raw_metadata'], ensure_ascii=False, indent=2, default=str), language='json')
