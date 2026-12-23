"""Frontend (Streamlit): SOLO habla con la API por HTTP. No tiene credenciales del proveedor ni llama al RAG.

Basado en el esqueleto del curso (clase 12). Lo levanta ./start.sh (o make start). A mano:

    API_URL=http://localhost:8000 FRONTEND_API_KEY=<una clave de API_KEYS> streamlit run frontend/app.py

Páginas:
    Chat      cada conversación es un hilo de tickets.db: se crea con la primera pregunta, cada POST /predict lleva
              su thread_id y la API guarda ahí la pregunta, la respuesta y su estado. Las conversaciones
              anteriores del usuario se pueden reabrir desde la barra lateral.
    Tickets   los tickets del usuario, con su contexto recuperado y la conversación desde la que se abrieron.

El historial se sigue mandando en cada pedido (campo history, el contrato del TP).
"""
import os
from pathlib import Path

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / '.env')
API_URL = os.environ.get('API_URL', 'http://localhost:8000')
API_KEY = os.environ.get('FRONTEND_API_KEY', '')
DEFAULT_USER = os.environ.get('FRONTEND_USER', 'dev')   # usuario precargado, editable en la barra lateral
MAX_HISTORY = 30    # mensajes de historial que acepta POST /predict

st.set_page_config(page_title='Asistente JavaScript', page_icon='📘')


def api(method: str, path: str, **kwargs) -> tuple[int | None, dict | list | str]:
    """Llama a la API con la clave del frontend.

    Returns:
        (estado HTTP, cuerpo JSON), o (None, mensaje) si no se pudo conectar.
    """
    try:
        r = httpx.request(method, f'{API_URL}{path}', timeout=120, headers={'X-API-Key': API_KEY}, **kwargs)
        return r.status_code, r.json()
    except (httpx.HTTPError, ValueError) as err:
        return None, f'No pude conectarme con la API en {API_URL}: {err}'


def error_text(status: int | None, data) -> str:
    """Mensaje de error de una respuesta de la API."""
    if status is None:
        return f'⚠️ {data}'
    detail = data.get('detail') or data.get('error') if isinstance(data, dict) else data
    return f'⚠️ Error {status}: {detail}'


def show_details(details: dict, debug: bool):
    """Muestra el trace_id y, en modo debug, los chunks recuperados y el estado."""
    st.caption(f'trace_id `{details.get("trace_id") or "-"}`')
    state = details.get('state')
    if debug and state:
        with st.expander(f'Chunks recuperados ({len(state.get("retrieved_docs", []))})'):
            for doc in state.get('retrieved_docs', []):
                cited = '⭐ ' if doc['n'] in state.get('citations', []) else ''
                section = f' › {doc["heading"]}' if doc.get('heading') else ''
                st.markdown(f'{cited}**[{doc["n"]}]** [{doc["title"]}{section}]({doc["url"]}) — `{doc["score"]}`')
        with st.expander('Estado'):
            st.json(state, expanded=False)


def reset_conversation():
    """Conversación nueva: el hilo se crea con la primera pregunta."""
    st.session_state.thread_id = None
    st.session_state.history = []     # [{"role": "user"|"assistant", "content": str}]
    st.session_state.details = []     # por cada respuesta: {"trace_id", "state"}


def load_thread(thread_id: str | None, user: str):
    """Reabre un hilo guardado: sus mensajes y el estado de cada respuesta."""
    if thread_id is None:
        reset_conversation()
        return
    status, data = api('GET', f'/threads/{thread_id}', params={'user': user})
    if status != 200:
        st.session_state.load_error = error_text(status, data)
        return
    reset_conversation()
    st.session_state.thread_id = thread_id
    for m in data['messages']:
        st.session_state.history.append({'role': m['role'], 'content': m['content']})
        if m['role'] == 'assistant':
            st.session_state.details.append({'trace_id': m['trace_id'], 'state': m['state']})


def thread_label(thread: dict | None) -> str:
    """Texto de un hilo en el selector."""
    if thread is None:
        return '— conversación nueva —'
    tickets = f' · 🎫 {thread["n_tickets"]}' if thread['n_tickets'] else ''
    return f'{thread["title"] or "(sin título)"} · {thread["updated_at"][:16]}{tickets}'


def chat_page():
    """La conversación con el asistente, guardada como hilo."""
    st.title('📘 Asistente de la JavaScript Guide')
    user, debug = st.session_state.user.strip(), st.session_state.debug
    if 'history' not in st.session_state or st.session_state.get('thread_user') != user:
        reset_conversation()            # otro usuario: sus hilos son otros
        st.session_state.thread_user = user

    with st.sidebar:
        st.button('Nueva conversación', on_click=reset_conversation)
        status, data = api('GET', '/threads', params={'user': user}) if user else (200, [])
        threads = {t['id']: t for t in data} if status == 200 else {}
        if status != 200:
            st.caption(error_text(status, data))
        # el selector sigue al hilo abierto
        st.session_state.thread_choice = st.session_state.thread_id if st.session_state.thread_id in threads else None
        st.selectbox('Conversaciones', [None, *threads], key='thread_choice', placeholder=thread_label(None),
                     format_func=lambda tid: thread_label(threads.get(tid)) if tid else thread_label(None),
                     on_change=lambda: load_thread(st.session_state.thread_choice, user))
    if error := st.session_state.pop('load_error', None):
        st.error(error)

    answer_details = iter(st.session_state.details)
    for message in st.session_state.history:
        with st.chat_message(message['role']):
            st.markdown(message['content'])
            if message['role'] == 'assistant':
                show_details(next(answer_details, {}), debug)

    if prompt := st.chat_input('Preguntá sobre JavaScript', disabled=not user):
        with st.chat_message('user'):
            st.markdown(prompt)
        data, text = {}, None
        if st.session_state.thread_id is None:
            status, created = api('POST', '/threads', json={'user': user})
            if status == 200:
                st.session_state.thread_id = created['id']
            else:
                text = error_text(status, created)
        if text is None:
            with st.spinner('Pensando...'):
                status, data = api('POST', '/predict', json={
                    'user': user, 'prompt': prompt, 'history': st.session_state.history[-MAX_HISTORY:],
                    'debug': debug, 'thread_id': st.session_state.thread_id})
            text = data['response'] if status == 200 else error_text(status, data)
            data = data if status == 200 else {}
        st.session_state.history += [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': text}]
        st.session_state.details.append({'trace_id': data.get('trace_id'), 'state': data.get('state')})
        st.rerun()      # para que el hilo nuevo aparezca en el selector

    if not user:
        st.info('Ingresá tu usuario en la barra lateral para empezar.')


def tickets_page():
    """Los tickets del usuario, con su contexto y la conversación desde la que se abrieron."""
    st.title('🎫 Tickets')
    user = st.session_state.user.strip()
    if not user:
        st.info('Ingresá tu usuario en la barra lateral.')
        return
    status, tickets = api('GET', '/tickets', params={'user': user})
    if status != 200:
        st.error(error_text(status, tickets))
        return
    if not tickets:
        st.info(f'{user} no tiene tickets.')
        return
    st.caption(f'{len(tickets)} ticket(s) de {user}. Elegí uno para ver el detalle.')
    columns = ['id', 'estado', 'pregunta', 'fecha_creacion', 'motivo_escalamiento', 'thread_id']
    selection = st.dataframe([{c: t[c] for c in columns} for t in tickets], hide_index=True,
                             on_select='rerun', selection_mode='single-row', key='ticket_table')
    rows = selection.selection.rows
    if not rows:
        return
    ticket = tickets[rows[0]]
    st.subheader(f'Ticket {ticket["id"]} · {ticket["estado"]}')
    st.markdown(f'**Pregunta:** {ticket["pregunta"]}')
    if ticket['motivo_escalamiento']:
        st.markdown(f'**Motivo del escalamiento:** {ticket["motivo_escalamiento"]}')
    st.caption(f'creado {ticket["fecha_creacion"]} · trace_id `{ticket["trace_id"] or "-"}`')
    with st.expander(f'Contexto recuperado ({len(ticket["contexto_recuperado"])})'):
        st.json(ticket['contexto_recuperado'], expanded=True)
    if not ticket['thread_id']:
        st.caption('Sin conversación asociada.')
        return
    status, thread = api('GET', f'/threads/{ticket["thread_id"]}', params={'user': user})
    if status != 200:
        st.error(error_text(status, thread))
        return
    st.markdown(f'**Conversación:** {thread["title"] or "(sin título)"} · `{thread["id"]}`')
    for m in thread['messages']:
        with st.chat_message(m['role']):
            st.markdown(m['content'])
            if m['role'] == 'assistant':
                show_details({'trace_id': m['trace_id'], 'state': m['state']}, st.session_state.debug)


with st.sidebar:
    st.text_input('Usuario', value=DEFAULT_USER, key='user')
    st.toggle('debug (ver chunks recuperados y estado)', key='debug')
if not API_KEY:
    st.warning('Falta FRONTEND_API_KEY en el .env (una de las claves de API_KEYS).')

st.navigation([st.Page(chat_page, title='Chat', icon='💬', default=True),
               st.Page(tickets_page, title='Tickets', icon='🎫')]).run()
