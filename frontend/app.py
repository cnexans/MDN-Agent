"""Frontend (Streamlit): SOLO habla con la API por HTTP. No tiene credenciales del proveedor ni llama al RAG.

Basado en el esqueleto del curso (clase 12). Lo levanta ./start.sh (o make start). A mano:

    API_URL=http://localhost:8000 FRONTEND_API_KEY=<una clave de API_KEYS> streamlit run frontend/app.py

El historial de la conversación vive en la sesión de Streamlit y se manda a la API en cada pedido.
"""
import os
from pathlib import Path

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / '.env', override=True)
API_URL = os.environ.get('API_URL', 'http://localhost:8000')
API_KEY = os.environ.get('FRONTEND_API_KEY', '')
DEFAULT_USER = os.environ.get('FRONTEND_USER', 'dev')   # usuario precargado, editable en la barra lateral

st.set_page_config(page_title='Asistente JavaScript', page_icon='📘')
st.title('📘 Asistente de la JavaScript Guide')

with st.sidebar:
    user = st.text_input('Usuario', value=DEFAULT_USER, key='user')
    debug = st.toggle('debug (ver chunks recuperados y estado)')
    if st.button('Nueva conversación'):
        st.session_state.history = []
        st.session_state.details = []

if not API_KEY:
    st.warning('Falta FRONTEND_API_KEY en el .env (una de las claves de API_KEYS).')

if 'history' not in st.session_state:
    st.session_state.history = []     # [{"role": "user"|"assistant", "content": str}]
    st.session_state.details = []     # por cada respuesta: {"trace_id", "state"}


def show_details(details: dict):
    """Muestra el trace_id y, si hubo debug, los chunks recuperados y el estado."""
    st.caption(f'trace_id `{details.get("trace_id", "-")}`')
    state = details.get('state')
    if state:
        with st.expander(f'Chunks recuperados ({len(state.get("retrieved_docs", []))})'):
            for doc in state.get('retrieved_docs', []):
                cited = '⭐ ' if doc['n'] in state.get('citations', []) else ''
                section = f' › {doc["heading"]}' if doc.get('heading') else ''
                st.markdown(f'{cited}**[{doc["n"]}]** [{doc["title"]}{section}]({doc["url"]}) — `{doc["score"]}`')
        with st.expander('Estado'):
            st.json(state, expanded=False)


answer_details = iter(st.session_state.details)
for message in st.session_state.history:
    with st.chat_message(message['role']):
        st.markdown(message['content'])
        if message['role'] == 'assistant':
            show_details(next(answer_details, {}))

if prompt := st.chat_input('Preguntá sobre JavaScript', disabled=not user.strip()):
    with st.chat_message('user'):
        st.markdown(prompt)

    data = {}
    try:
        with st.spinner('Pensando...'):
            r = httpx.post(f'{API_URL}/predict', timeout=120, headers={'X-API-Key': API_KEY},
                           json={'user': user.strip(), 'prompt': prompt,
                                 'history': st.session_state.history, 'debug': debug})
        data = r.json()
        text = data['response'] if r.status_code == 200 else f'⚠️ Error {r.status_code}: {data.get("detail")}'
    except (httpx.HTTPError, ValueError) as err:
        text = f'⚠️ No pude conectarme con la API en {API_URL}: {err}'

    details = {'trace_id': data.get('trace_id', '-'), 'state': data.get('state')}
    with st.chat_message('assistant'):
        st.markdown(text)
        show_details(details)

    st.session_state.history += [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': text}]
    st.session_state.details.append(details)

if not user.strip():
    st.info('Ingresá tu usuario en la barra lateral para empezar.')
