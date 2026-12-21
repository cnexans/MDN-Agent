"""UI de desarrollo del RAG: llama al módulo directamente (no a la API) y muestra lo que pasa adentro.

    make dev-ui
"""
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from backend.llm.chat import OpenAIChat
from backend.rag.embeddings import OpenAIEmbeddings
from backend.rag.v0_naive import SYSTEM, NaiveRAG
from backend.rag.retrieval import DenseRetriever

REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / '.env', override=True)

st.set_page_config(page_title='MDN RAG · dev', layout='wide')


@st.cache_resource
def get_rag(chroma_dir: str) -> NaiveRAG:
    """Arma el naive RAG una sola vez por carpeta de Chroma."""
    api_key = os.environ.get('OPENAI_API_KEY')
    retriever = DenseRetriever(OpenAIEmbeddings('text-embedding-3-small', api_key), chroma_dir)
    return NaiveRAG(retriever, OpenAIChat('gpt-6-luna', api_key, temperature=0))


with st.sidebar:
    st.header('Configuración')
    chroma_dir = st.text_input('Carpeta de Chroma', 'data/chroma')
    k = st.slider('top-k', 1, 20, 5)
    show_prompt = st.checkbox('Mostrar prompt')

rag = get_rag(chroma_dir)
rag.k = k
st.sidebar.caption(f'Colección `{rag.retriever.collection_name}` · {rag.retriever.collection.count()} chunks')

st.title('MDN RAG · naive')
with st.form('query'):
    question = st.text_area('Pregunta', placeholder='How do closures capture variables?')
    submitted = st.form_submit_button('Preguntar')

if submitted and question.strip():
    tokens_before = rag.llm.tokens_used
    with st.spinner('Recuperando y generando...'):
        answer = rag.answer(question.strip())

    st.subheader('Respuesta')
    st.markdown(answer.text)
    citations = ', '.join(f'[{n}]' for n in answer.citations) or 'ninguna'
    st.caption(f'Citas: {citations} · válidas: {"sí" if answer.valid_citations else "no"} · '
               f'tokens de generación: {rag.llm.tokens_used - tokens_before}')

    st.subheader(f'Chunks recuperados ({len(answer.chunks)})')
    for i, c in enumerate(answer.chunks, start=1):
        cited = '⭐ ' if i in answer.citations else ''
        title = f'{cited}[{i}] {c.title}' + (f' › {c.heading}' if c.heading else '') + f' — {c.score:.3f}'
        with st.expander(title):
            st.caption(f'`{c.chunk_id}` · [{c.slug}]({c.url})')
            st.text(c.text)

    if show_prompt:
        st.subheader('Prompt')
        st.code(SYSTEM, language=None)
        st.code(answer.prompt, language=None)
