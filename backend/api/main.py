"""API del asistente, con el contrato del TP. Desde la raíz del repo:

    make api        (uvicorn backend.api.main:app --port 8000; documentación en http://localhost:8000/docs)

Rutas:
    POST /predict, GET /health          la versión del RAG elegida con RAG_VERSION (el contrato del TP)
    POST /v0/predict, GET /v0/health    una versión fija: un prefijo por cada versión de backend/rag/versions.py

El historial de la conversación lo manda el cliente en cada pedido (campo history) y se le pasa al LLM.

Variables de entorno:
    API_KEYS        claves de las aplicaciones cliente, "clave1:cliente1,clave2:cliente2"
    OPENAI_API_KEY  para embeddings y generación
    CHROMA_DIR      carpeta de Chroma (por defecto data/chroma)
    RAG_VERSION     versión que atienden las rutas de la raíz (por defecto la de DEFAULT_VERSION)
"""
import logging
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable, Literal

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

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


class PredictResponse(BaseModel):
    """Respuesta de POST /predict. state solo va cuando debug es true."""
    response: str
    trace_id: str
    state: dict | None = None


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
               api_keys: dict[str, str] | None = None) -> FastAPI:
    """Crea la app. Los parámetros permiten inyectar versiones y claves falsas en los tests.

    Args:
        rag_factories: versión -> función que la arma al arrancar. Si es None, todas las de VERSIONS.
        default_version: versión de las rutas de la raíz. Si es None, RAG_VERSION o DEFAULT_VERSION.
        api_keys: claves de los clientes. Si es None, se leen de API_KEYS (fail fast si falta).

    Returns:
        La aplicación FastAPI.
    """
    factories = rag_factories if rag_factories is not None else default_factories()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load_dotenv(REPO_ROOT / '.env', override=True)
        app.state.api_keys = api_keys if api_keys is not None else parse_api_keys(os.environ.get('API_KEYS', ''))
        app.state.default_version = default_version or os.environ.get('RAG_VERSION', DEFAULT_VERSION)
        if app.state.default_version not in factories:     # fail fast: una versión mal escrita no arranca
            raise ValueError(f'RAG_VERSION={app.state.default_version!r} no existe; versiones: {list(factories)}')
        app.state.rags = {name: factory() for name, factory in factories.items()}
        logger.info('API lista: %d cliente(s), versiones %s, raíz -> %s', len(app.state.api_keys),
                    list(app.state.rags), app.state.default_version)
        yield

    app = FastAPI(title='MDN JavaScript Guide · asistente', version='0.1.0', lifespan=lifespan)

    def client_name(request: Request, x_api_key: str | None = Header(default=None)) -> str:
        """Identifica a la aplicación cliente por el encabezado X-API-Key."""
        if x_api_key:
            for key, client in request.app.state.api_keys.items():
                if secrets.compare_digest(x_api_key, key):     # comparación en tiempo constante
                    return client
        raise HTTPException(401, 'Falta la API key o es inválida (encabezado X-API-Key).')

    def answer_with(version: str, body: PredictRequest, rags: dict, client: str) -> PredictResponse:
        """Responde la pregunta con una versión del RAG, usando el historial que manda el cliente."""
        trace_id = uuid.uuid4().hex
        rag = rags[version]
        history = [m.model_dump() for m in body.history]
        started = time.perf_counter()
        answer = rag.answer(body.prompt, history=history)
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        logger.info('trace_id=%s version=%s cliente=%s user=%s historial=%d chunks=%s latencia_ms=%s', trace_id,
                    version, client, body.user, len(history), [c.chunk_id for c in answer.chunks], latency_ms)

        state = None
        if body.debug:   # sin el system prompt ni credenciales; evaluar.py lee de acá todo lo que necesita
            state = {
                'route': 'rag',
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
        return PredictResponse(response=answer.text, trace_id=trace_id, state=state)

    def health():
        """Liveness: el proceso responde."""
        return {'status': 'ok'}

    def add_routes(router, version: str | None):
        """GET /health y POST /predict; version None es la de la raíz (RAG_VERSION)."""
        router.add_api_route('/health', health, methods=['GET'])

        # 'def' y no 'async def': las llamadas al modelo son bloqueantes; FastAPI corre esto en un pool de hilos
        def predict(body: PredictRequest, request: Request, client: str = Depends(client_name)):
            """Responde la pregunta con el RAG, usando el historial que manda el cliente."""
            return answer_with(version or request.app.state.default_version, body, request.app.state.rags, client)

        router.add_api_route('/predict', predict, methods=['POST'], response_model=PredictResponse,
                             response_model_exclude_none=True,
                             summary=f'Predict ({version})' if version else 'Predict (RAG_VERSION)')

    add_routes(app, None)
    for version in factories:
        router = APIRouter(prefix=f'/{prefix(version)}', tags=[version])
        add_routes(router, version)
        app.include_router(router)
    return app


setup_logging()
app = create_app()
