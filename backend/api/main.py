"""API del asistente, con el contrato del TP. Desde la raíz del repo:

    make api        (uvicorn backend.api.main:app --port 8000; documentación en http://localhost:8000/docs)

Rutas:
    POST /predict, GET /health          la versión del RAG elegida con RAG_VERSION (el contrato del TP)
    GET /ready                          503 si el índice no corresponde al modelo de embeddings configurado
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

La configuración sale de las variables de entorno (backend/config.py; valores en .env.example), validadas al
arrancar: si falta o es inválida alguna, la API no arranca. Las que usa directamente:
    API_KEYS        claves de las aplicaciones cliente, "clave1:cliente1,clave2:cliente2"
    OPENAI_API_KEY  para embeddings y generación
    CHROMA_DIR      carpeta de Chroma
    RAG_VERSION     versión que atienden las rutas de la raíz
    TICKETS_DB      base SQLite de tickets e hilos (se crea al arrancar)
    EMBEDDING_MODEL, EMBEDDING_DIMENSION, CHUNKER    el índice que verifica /ready
    LOG_FORMAT      formato de los logs: json (por defecto en la API) o text (el de los scripts)

Observabilidad: los logs salen en JSON por la salida estándar, un evento por línea, con el trace_id del pedido.
Cada pedido emite un span por etapa (nodo del grafo o paso del RAG), por llamada al modelo y por herramienta
(backend/observability.py), y termina con el span 'predict', con la latencia por etapa, los tokens y el costo
estimado. Cada POST /predict queda además en la tabla requests de tickets.db (backend/db/request_log.py).
"""
import logging
import secrets
import sqlite3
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
from backend.config import load_settings, parse_api_keys
from backend.db import init_db, threads, tickets
from backend.db.request_log import save_request
from backend.log import setup_logging
from backend.observability import REQUEST, RequestStats, span, trace
from backend.rag.ingestion.ingestor import default_collection_name
from backend.rag.retrieval.index_check import index_problem
from backend.rag.versions import VERSIONS, prefix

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


def default_factories(chroma_dir: str) -> dict[str, Callable]:
    """Una función por versión que la arma con su propia configuración (la misma que usa la evaluación) sobre
    el índice de chroma_dir (CHROMA_DIR)."""
    return {name: (lambda build=build: build(chroma_dir)) for name, build in VERSIONS.items()}


def create_app(rag_factories: dict[str, Callable] | None = None, default_version: str | None = None,
               api_keys: dict[str, str] | None = None, db_path: str | None = None) -> FastAPI:
    """Crea la app. Los parámetros permiten inyectar versiones, claves y base falsas en los tests.

    Args:
        rag_factories: versión -> función que la arma al arrancar. Si es None, todas las de VERSIONS.
        default_version: versión de las rutas de la raíz. Si es None, RAG_VERSION.
        api_keys: claves de los clientes. Si es None, se leen de API_KEYS.
        db_path: ruta de tickets.db. Si es None, TICKETS_DB.

    Returns:
        La aplicación FastAPI. Al arrancar valida la configuración (backend/config.py) y no arranca si falta o es
        inválida alguna variable; OPENAI_API_KEY y API_KEYS se exigen solo si no se inyectan versiones y claves.
    """
    versions = list(rag_factories if rag_factories is not None else VERSIONS)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load_dotenv(REPO_ROOT / '.env')
        settings = load_settings(require=[name for name, given in (('OPENAI_API_KEY', rag_factories),
                                                                   ('API_KEYS', api_keys)) if given is None])
        app.state.settings = settings
        app.state.api_keys = api_keys if api_keys is not None else parse_api_keys(settings.api_keys.get_secret_value())
        app.state.default_version = default_version or settings.rag_version
        factories = rag_factories if rag_factories is not None else default_factories(settings.chroma_dir)
        if app.state.default_version not in factories:     # fail fast: una versión mal escrita no arranca
            raise ValueError(f'RAG_VERSION={app.state.default_version!r} no existe; versiones: {list(factories)}')
        app.state.db = db_path or settings.tickets_db
        init_db(app.state.db)
        app.state.rags = {name: factory() for name, factory in factories.items()}
        # readiness: el índice tiene que corresponder al modelo de embeddings configurado (si no, /ready da 503)
        app.state.index_problem = index_problem(
            settings.chroma_dir, default_collection_name(settings.embedding_model_name, settings.chunker),
            settings.embedding_model_name, settings.embedding_dimension)
        if app.state.index_problem:
            logger.warning('El índice no corresponde al modelo de embeddings configurado (/ready responde 503): %s',
                           app.state.index_problem)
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
        context = ToolContext(db, body.user, body.thread_id, trace_id)    # para las herramientas del agente (v3)
        request = {'trace_id': trace_id, 'client': client, 'user': body.user, 'version': version,
                   'thread_id': body.thread_id}
        # todos los eventos del pedido llevan su trace_id; el span del pedido es su último evento, con el costo
        with trace(trace_id, collect=True) as stats, \
                span('predict', REQUEST, version=version, client=client, user=body.user, history=len(history)) as root:
            started = time.perf_counter()
            try:
                answer = rag.answer(body.prompt, history=history, context=context)
            except Exception as e:
                record_request(db, stats, **request, status='error', error=type(e).__name__,
                               latency_ms=round((time.perf_counter() - started) * 1000, 1), usage={})
                raise
            latency_ms = round((time.perf_counter() - started) * 1000, 1)
            usage = usage_by_step(answer, stats)
            route = getattr(answer, 'route', 'rag')
            record_request(db, stats, **request, status='ok', route=route, latency_ms=latency_ms, usage=usage)
            root.set(route=route, chunks=[c.chunk_id for c in answer.chunks], latency_ms=latency_ms,
                     stage_ms=stats.stage_ms, usage=usage, input_tokens=stats.input_tokens,
                     output_tokens=stats.output_tokens, cost_usd=stats.cost_usd,
                     **({'unpriced_models': stats.unpriced_models} if stats.unpriced_models else {}))
            return state_response(answer, body, version, rag, history, latency_ms, stats, trace_id, db)

    def state_response(answer, body: PredictRequest, version: str, rag, history: list[dict], latency_ms: float,
                       stats: RequestStats, trace_id: str, db: str) -> PredictResponse:
        """Arma el estado de la respuesta, lo guarda en el hilo si el pedido trae thread_id y arma la respuesta."""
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
            'stage_ms': stats.stage_ms,      # milisegundos por etapa (nodo del grafo o paso del RAG)
            'cost_usd': stats.cost_usd,      # costo estimado del pedido (None si algún modelo no tiene tarifa)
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

    @app.get('/ready')
    def ready(request: Request):
        """Readiness: 200 si el índice corresponde al modelo de embeddings configurado (colección con vectores de
        ese modelo y esa dimensión); si no, 503 con el motivo."""
        problem = request.app.state.index_problem
        if problem:
            return JSONResponse({'status': 'not_ready', 'reason': problem}, status_code=503)
        return {'status': 'ready'}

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
    for version in versions:
        router = APIRouter(prefix=f'/{prefix(version)}', tags=[version])
        add_routes(router, version)
        app.include_router(router)
    return app


def usage_by_step(answer, stats: RequestStats) -> dict:
    """Tokens de cada paso según la API, como los devuelve state: los del agente (router, rewrite, generation,
    tools) o los de la reescritura y la generación, más los de los embeddings de la búsqueda."""
    steps = dict(getattr(answer, 'step_usage', None) or {})
    if not steps:
        steps = {key: value for key, value in [('rewrite', getattr(answer, 'rewrite_usage', None)),
                                               ('generation', answer.usage)] if value}
    if stats.embedding_tokens:
        steps['embeddings'] = {'input': stats.embedding_tokens}
    return steps


def record_request(db: str, stats: RequestStats, **row):
    """Guarda el pedido en el registro de pedidos (tabla requests), con la latencia por etapa, los tokens y el
    costo de sus spans. Si la base falla, lo deja en el log y el pedido sigue."""
    try:
        save_request(db, **row, stage_ms=stats.stage_ms, input_tokens=stats.input_tokens,
                     output_tokens=stats.output_tokens, cost_usd=stats.cost_usd)
    except sqlite3.Error as e:
        logger.warning('no se pudo guardar el pedido en el registro de pedidos: %s', e)


def tool_response(name: str, arguments: dict, ctx: ToolContext) -> JSONResponse:
    """Ejecuta una herramienta de tickets y devuelve su resultado con el trace_id; un error de la herramienta
    va con su estado HTTP (ver ERROR_STATUS)."""
    with trace(ctx.trace_id):      # los eventos de la herramienta llevan el trace_id del pedido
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


load_dotenv(REPO_ROOT / '.env')       # LOG_FORMAT puede venir del .env (sin pisar el entorno)
setup_logging(default_format='json')
app = create_app()
