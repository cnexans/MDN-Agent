"""API del asistente: POST /predict y GET /health, con el contrato del TP. Desde la raíz del repo:

    make api        (uvicorn backend.api.main:app --port 8000; documentación en http://localhost:8000/docs)

Por ahora /predict responde con el naive RAG; el historial de la conversación lo manda el cliente en
cada pedido (campo history) y se le pasa al LLM.

Variables de entorno:
    API_KEYS        claves de las aplicaciones cliente, "clave1:cliente1,clave2:cliente2"
    OPENAI_API_KEY  para embeddings y generación
    CHROMA_DIR      carpeta de Chroma (por defecto data/chroma)
    TOP_K           chunks en el contexto (por defecto 5)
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
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from backend.llm.chat import OpenAIChat
from backend.log import setup_logging
from backend.rag.embeddings import OpenAIEmbeddings
from backend.rag.naive import NaiveRAG
from backend.rag.retrieval import DenseRetriever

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


def default_rag() -> NaiveRAG:
    """Naive RAG con OpenAI y la colección de data/chroma (o CHROMA_DIR)."""
    api_key = os.environ.get('OPENAI_API_KEY')
    k = int(os.environ.get('TOP_K', 5))
    retriever = DenseRetriever(OpenAIEmbeddings('text-embedding-3-small', api_key),
                               os.environ.get('CHROMA_DIR', 'data/chroma'), k=k)
    return NaiveRAG(retriever, OpenAIChat('gpt-4.1-mini', api_key, temperature=0), k)


def create_app(rag_factory: Callable[[], NaiveRAG] = default_rag, api_keys: dict[str, str] | None = None) -> FastAPI:
    """Crea la app. Los parámetros permiten inyectar un RAG y claves falsas en los tests.

    Args:
        rag_factory: crea el pipeline al arrancar.
        api_keys: claves de los clientes. Si es None, se leen de API_KEYS (fail fast si falta).

    Returns:
        La aplicación FastAPI.
    """
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load_dotenv(REPO_ROOT / '.env', override=True)
        app.state.api_keys = api_keys if api_keys is not None else parse_api_keys(os.environ.get('API_KEYS', ''))
        app.state.rag = rag_factory()
        logger.info('API lista: %d cliente(s), k=%d', len(app.state.api_keys), app.state.rag.k)
        yield

    app = FastAPI(title='MDN JavaScript Guide · asistente', version='0.1.0', lifespan=lifespan)

    def client_name(request: Request, x_api_key: str | None = Header(default=None)) -> str:
        """Identifica a la aplicación cliente por el encabezado X-API-Key."""
        if x_api_key:
            for key, client in request.app.state.api_keys.items():
                if secrets.compare_digest(x_api_key, key):     # comparación en tiempo constante
                    return client
        raise HTTPException(401, 'Falta la API key o es inválida (encabezado X-API-Key).')

    @app.get('/health')
    def health():
        """Liveness: el proceso responde."""
        return {'status': 'ok'}

    @app.post('/predict', response_model=PredictResponse, response_model_exclude_none=True)
    def predict(body: PredictRequest, request: Request, client: str = Depends(client_name)):
        """Responde la pregunta con el RAG, usando el historial que manda el cliente."""
        # 'def' y no 'async def': las llamadas al modelo son bloqueantes; FastAPI corre esto en un pool de hilos
        trace_id = uuid.uuid4().hex
        rag: NaiveRAG = request.app.state.rag
        history = [m.model_dump() for m in body.history]
        started = time.perf_counter()
        answer = rag.answer(body.prompt, history=history)
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        logger.info('trace_id=%s cliente=%s user=%s historial=%d chunks=%s latencia_ms=%s',
                    trace_id, client, body.user, len(history), [c.chunk_id for c in answer.chunks], latency_ms)

        state = None
        if body.debug:   # sin el system prompt ni credenciales
            state = {
                'route': 'rag',
                'messages': [*history, {'role': 'user', 'content': body.prompt},
                             {'role': 'assistant', 'content': answer.text}],
                'retrieved_docs': [
                    {'n': i, 'chunk_id': c.chunk_id, 'title': c.title, 'heading': c.heading,
                     'score': round(c.score, 4), 'url': c.url}
                    for i, c in enumerate(answer.chunks, start=1)
                ],
                'citations': answer.citations,
                'valid_citations': answer.valid_citations,
                'latency_ms': latency_ms,
            }
        return PredictResponse(response=answer.text, trace_id=trace_id, state=state)

    return app


setup_logging()
app = create_app()
