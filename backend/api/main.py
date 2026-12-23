"""API del asistente, con el contrato del TP. Desde la raíz del repo:

    make api        (uvicorn backend.api.main:app --port 8000; documentación en http://localhost:8000/docs)

Rutas:
    POST /predict, GET /health          la versión del RAG elegida con RAG_VERSION (el contrato del TP)
    POST /v0/predict, GET /v0/health    una versión fija: un prefijo por cada versión de backend/rag/versions.py
    POST /threads, GET /threads         crear y listar los hilos de conversación de un usuario
    GET /threads/{id}                   un hilo con sus mensajes (y el estado de cada respuesta) y sus tickets
    POST /tickets, GET /tickets         crear_ticket y la lista de tickets de un usuario
    GET /tickets/{id}                   consultar_estado_ticket
    POST /tickets/{id}/escalate         escalar_ticket

El historial de la conversación lo manda el cliente en cada pedido (campo history) y se le pasa al LLM. Si el
pedido trae thread_id (el chat lo manda; evaluar.py no), la pregunta y la respuesta, con su trace_id y su estado,
se guardan en ese hilo de tickets.db. Los hilos y tickets son siempre del usuario del pedido: uno ajeno responde
igual que uno inexistente.

Variables de entorno:
    API_KEYS        claves de las aplicaciones cliente, "clave1:cliente1,clave2:cliente2"
    OPENAI_API_KEY  para embeddings y generación
    CHROMA_DIR      carpeta de Chroma (por defecto data/chroma)
    RAG_VERSION     versión que atienden las rutas de la raíz (por defecto la de DEFAULT_VERSION)
    TICKETS_DB      base SQLite de tickets e hilos (por defecto data/tickets.db; se crea al arrancar)
"""
import logging
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Callable, Literal

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from backend.agent.tools import ToolContext, execute_tool
from backend.db import init_db, threads, tickets
from backend.log import setup_logging
from backend.rag.versions import DEFAULT_VERSION, VERSIONS, prefix

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]


class Message(BaseModel):
    """Un mensaje previo de la conversación."""
    role: Literal['user', 'assistant']          # 'system' no: el cliente no manda instrucciones de sistema
    content: str = Field(max_length=10_000)


class PredictRequest(BaseModel):
    """Cuerpo de POST /predict."""
    user: str = Field(min_length=1, max_length=100, description='usuario ingresado en el frontend')
    prompt: str = Field(min_length=1, max_length=4_000)
    history: list[Message] = Field(default=[], max_length=30)
    debug: bool = False
    thread_id: str | None = Field(default=None, max_length=64,
                                  description='opcional: hilo de tickets.db donde se guarda la conversación')


class PredictResponse(BaseModel):
    """Respuesta de POST /predict. state solo va cuando debug es true."""
    response: str
    trace_id: str
    state: dict | None = None


UserName = Annotated[str, Field(min_length=1, max_length=100, description='usuario ingresado en el frontend')]


class NewThread(BaseModel):
    """Cuerpo de POST /threads."""
    user: UserName
    title: str | None = Field(default=None, max_length=200)


class NewTicket(BaseModel):
    """Cuerpo de POST /tickets: los argumentos de crear_ticket (los valida la herramienta) más el usuario y el
    hilo, que pone el código."""
    user: UserName
    pregunta: str
    contexto_recuperado: list[dict] = []
    thread_id: str | None = Field(default=None, max_length=64)


class Escalation(BaseModel):
    """Cuerpo de POST /tickets/{id}/escalate: el motivo (lo valida escalar_ticket) y el usuario."""
    user: UserName
    motivo: str


# código de error de una herramienta -> estado HTTP
ERROR_STATUS = {'not_found': 404, 'resolved': 409, 'invalid_args': 422, 'unknown_tool': 500}


def parse_api_keys(value: str) -> dict[str, str]:
    """Lee API_KEYS ("clave1:cliente1,clave2:cliente2").

    Args:
        value: el valor de la variable.

    Returns:
        Dict clave -> nombre del cliente.

    Raises:
        ValueError: si no hay ninguna clave bien formada.
    """
    pairs = [p.split(':', 1) for p in value.split(',') if ':' in p]
    keys = {k.strip(): c.strip() for k, c in pairs if k.strip() and c.strip()}
    if not keys:
        raise ValueError('API_KEYS está vacía o mal formada. Formato: "clave1:cliente1,clave2:cliente2"')
    return keys


def default_factories() -> dict[str, Callable]:
    """Una función por versión que la arma con su propia configuración (la misma que usa la evaluación) y
    CHROMA_DIR (se lee al arrancar la app)."""
    return {name: (lambda build=build: build(os.environ.get('CHROMA_DIR', 'data/chroma')))
            for name, build in VERSIONS.items()}


def create_app(rag_factories: dict[str, Callable] | None = None, default_version: str | None = None,
               api_keys: dict[str, str] | None = None, db_path: str | None = None) -> FastAPI:
    """Crea la app. Los parámetros permiten inyectar versiones, claves y base falsas en los tests.

    Args:
        rag_factories: versión -> función que la arma al arrancar. Si es None, todas las de VERSIONS.
        default_version: versión de las rutas de la raíz. Si es None, RAG_VERSION o DEFAULT_VERSION.
        api_keys: claves de los clientes. Si es None, se leen de API_KEYS (fail fast si falta).
        db_path: ruta de tickets.db. Si es None, TICKETS_DB o data/tickets.db.

    Returns:
        La aplicación FastAPI.
    """
    factories = rag_factories if rag_factories is not None else default_factories()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load_dotenv(REPO_ROOT / '.env')
        app.state.api_keys = api_keys if api_keys is not None else parse_api_keys(os.environ.get('API_KEYS', ''))
        app.state.default_version = default_version or os.environ.get('RAG_VERSION', DEFAULT_VERSION)
        if app.state.default_version not in factories:     # fail fast: una versión mal escrita no arranca
            raise ValueError(f'RAG_VERSION={app.state.default_version!r} no existe; versiones: {list(factories)}')
        app.state.db = db_path or os.environ.get('TICKETS_DB', 'data/tickets.db')
        init_db(app.state.db)
        app.state.rags = {name: factory() for name, factory in factories.items()}
        logger.info('API lista: %d cliente(s), versiones %s, raíz -> %s, base %s', len(app.state.api_keys),
                    list(app.state.rags), app.state.default_version, app.state.db)
        yield

    app = FastAPI(title='MDN JavaScript Guide · asistente', version='0.1.0', lifespan=lifespan)

    def client_name(request: Request, x_api_key: str | None = Header(default=None)) -> str:
        """Identifica a la aplicación cliente por el encabezado X-API-Key."""
        if x_api_key:
            for key, client in request.app.state.api_keys.items():
                if secrets.compare_digest(x_api_key, key):     # comparación en tiempo constante
                    return client
        raise HTTPException(401, 'Falta la API key o es inválida (encabezado X-API-Key).')

    def answer_with(version: str, body: PredictRequest, rags: dict, client: str, db: str) -> PredictResponse:
        """Responde la pregunta con una versión del RAG, usando el historial que manda el cliente, y si el pedido
        trae thread_id guarda la pregunta y la respuesta (con su estado) en ese hilo."""
        if body.thread_id and not threads.thread_exists(db, body.user, body.thread_id):
            raise HTTPException(404, 'No existe un hilo tuyo con ese id.')
        trace_id = uuid.uuid4().hex
        rag = rags[version]
        history = [m.model_dump() for m in body.history]
        started = time.perf_counter()
        context = ToolContext(db, body.user, body.thread_id, trace_id)    # para las herramientas del agente (v3)
        answer = rag.answer(body.prompt, history=history, context=context)
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        logger.info('trace_id=%s version=%s cliente=%s user=%s historial=%d chunks=%s latencia_ms=%s', trace_id,
                    version, client, body.user, len(history), [c.chunk_id for c in answer.chunks], latency_ms)

        # sin el system prompt ni credenciales; evaluar.py lee de acá todo lo que necesita
        state = {
            'route': getattr(answer, 'route', 'rag'),
            'ticket_id': getattr(answer, 'ticket_id', None),
            'version': version,
            'config': {key: value for key, value in rag.describe().items() if key != 'tokens'},
            'messages': [*history, {'role': 'user', 'content': body.prompt},
                         {'role': 'assistant', 'content': answer.text}],
            'retrieved_docs': [
                {'n': i, 'chunk_id': c.chunk_id, 'title': c.title, 'heading': c.heading,
                 'score': round(c.score, 4), 'url': c.url, 'slug': c.slug, 'text': c.text}
                for i, c in enumerate(answer.chunks, start=1)
            ],
            'citations': answer.citations,
            'valid_citations': answer.valid_citations,
            'usage': answer.usage,
            'latency_ms': latency_ms,
        }
        if hasattr(answer, 'queries'):   # versiones con reescritura: con qué se buscó y sus tokens
            state['rewrite'] = {'queries': answer.queries, 'usage': answer.rewrite_usage}
        if hasattr(answer, 'tool_calls'):   # el agente: idioma, herramientas invocadas y tokens de cada paso
            state['agent'] = {'language': answer.language, 'tool_calls': answer.tool_calls,
                              'usage': answer.step_usage}
        if body.thread_id:   # el hilo ya guarda los mensajes: el estado se guarda sin repetirlos
            threads.add_turn(db, body.user, body.thread_id, body.prompt, answer.text, trace_id,
                             {key: value for key, value in state.items() if key != 'messages'})
        return PredictResponse(response=answer.text, trace_id=trace_id, state=state if body.debug else None)

    def health():
        """Liveness: el proceso responde."""
        return {'status': 'ok'}

    def add_routes(router, version: str | None):
        """GET /health y POST /predict; version None es la de la raíz (RAG_VERSION)."""
        router.add_api_route('/health', health, methods=['GET'])

        # 'def' y no 'async def': las llamadas al modelo son bloqueantes; FastAPI corre esto en un pool de hilos
        def predict(body: PredictRequest, request: Request, client: str = Depends(client_name)):
            """Responde la pregunta con el RAG, usando el historial que manda el cliente."""
            return answer_with(version or request.app.state.default_version, body, request.app.state.rags, client,
                               request.app.state.db)

        router.add_api_route('/predict', predict, methods=['POST'], response_model=PredictResponse,
                             response_model_exclude_none=True,
                             summary=f'Predict ({version})' if version else 'Predict (RAG_VERSION)')

    add_routes(app, None)
    add_thread_and_ticket_routes(app, client_name)
    for version in factories:
        router = APIRouter(prefix=f'/{prefix(version)}', tags=[version])
        add_routes(router, version)
        app.include_router(router)
    return app


def tool_response(name: str, arguments: dict, ctx: ToolContext) -> JSONResponse:
    """Ejecuta una herramienta de tickets y devuelve su resultado con el trace_id; un error de la herramienta
    va con su estado HTTP (ver ERROR_STATUS)."""
    result = execute_tool(name, arguments, ctx)
    status = ERROR_STATUS.get(result.get('code'), 500) if 'error' in result else 200
    return JSONResponse({'trace_id': ctx.trace_id, **result}, status_code=status)


def add_thread_and_ticket_routes(app: FastAPI, client_name: Callable):
    """Rutas de hilos y tickets, para el chat y para probar las herramientas. Todas piden X-API-Key y actúan
    solo sobre lo del usuario del pedido."""
    router = APIRouter(dependencies=[Depends(client_name)])

    @router.post('/threads', tags=['threads'])
    def new_thread(body: NewThread, request: Request) -> dict:
        """Crea un hilo de conversación vacío; el chat manda su id en cada POST /predict."""
        return threads.create_thread(request.app.state.db, body.user, body.title)

    @router.get('/threads', tags=['threads'])
    def thread_list(request: Request, user: str = Query(min_length=1, max_length=100)) -> list[dict]:
        """Los hilos del usuario, el de actividad más reciente primero."""
        return threads.list_threads(request.app.state.db, user)

    @router.get('/threads/{thread_id}', tags=['threads'])
    def thread_detail(thread_id: str, request: Request, user: str = Query(min_length=1, max_length=100)) -> dict:
        """Un hilo con sus mensajes, el estado de cada respuesta y los tickets abiertos desde él."""
        thread = threads.get_thread(request.app.state.db, user, thread_id)
        if thread is None:
            raise HTTPException(404, 'No existe un hilo tuyo con ese id.')
        return thread

    @router.get('/tickets', tags=['tickets'])
    def ticket_list(request: Request, user: str = Query(min_length=1, max_length=100)) -> list[dict]:
        """Los tickets del usuario, del más nuevo al más viejo."""
        return tickets.list_tickets(request.app.state.db, user)

    @router.post('/tickets', tags=['tickets'])
    def new_ticket(body: NewTicket, request: Request):
        """crear_ticket: abre un ticket (o devuelve el mismo si se repite el pedido), ligado al hilo si viene."""
        db = request.app.state.db
        if body.thread_id and not threads.thread_exists(db, body.user, body.thread_id):
            raise HTTPException(404, 'No existe un hilo tuyo con ese id.')
        return tool_response('crear_ticket', {'pregunta': body.pregunta,
                                              'contexto_recuperado': body.contexto_recuperado},
                             ToolContext(db, body.user, body.thread_id, uuid.uuid4().hex))

    @router.get('/tickets/{ticket_id}', tags=['tickets'])
    def ticket_status(ticket_id: int, request: Request, user: str = Query(min_length=1, max_length=100)):
        """consultar_estado_ticket: un ticket ajeno responde igual que uno inexistente (404)."""
        return tool_response('consultar_estado_ticket', {'ticket_id': ticket_id},
                             ToolContext(request.app.state.db, user, trace_id=uuid.uuid4().hex))

    @router.post('/tickets/{ticket_id}/escalate', tags=['tickets'])
    def escalate(ticket_id: int, body: Escalation, request: Request):
        """escalar_ticket: 404 si es ajeno o no existe, 409 si ya está resuelto; uno ya escalado no cambia."""
        return tool_response('escalar_ticket', {'ticket_id': ticket_id, 'motivo': body.motivo},
                             ToolContext(request.app.state.db, body.user, trace_id=uuid.uuid4().hex))

    app.include_router(router)


setup_logging()
app = create_app()
