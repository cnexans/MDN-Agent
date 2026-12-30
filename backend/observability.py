"""Trazas de los pedidos: trace_id, spans y lo que consume cada pedido (latencia por etapa, tokens y costo).

Los spans no van a un exportador de OpenTelemetry: cada uno es un evento del log (una línea JSON con la API, ver
backend/log.py) que se emite al terminar, con su duración, su estado y sus atributos. Las llamadas al modelo usan
los nombres de atributos de las convenciones semánticas gen_ai.* de OpenTelemetry.

    with trace(trace_id, collect=True) as stats:      # el pedido: todos sus eventos llevan el trace_id
        with span('retrieve', kind=STAGE):            # una etapa (un nodo del grafo, o un paso del RAG)
            with model_span('openai', 'chat', 'gpt-6-luna') as s:   # una llamada al modelo
                ...
                s.set({INPUT_TOKENS: 120, OUTPUT_TOKENS: 30})
    stats.stage_ms, stats.input_tokens, stats.cost_usd

El trace_id, el span actual y las estadísticas del pedido viven en contextvars: cada pedido de la API corre en su
hilo (o en un contexto copiado, como los nodos de LangGraph), así que los pedidos en paralelo no se mezclan. Fuera
de una traza (los scripts de evaluación e ingesta) los spans se emiten en DEBUG, para no inundar su salida.
"""
import logging
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

from backend.llm.pricing import cost_usd

logger = logging.getLogger(__name__)

# tipos de span
REQUEST, STAGE, MODEL, TOOL = 'request', 'stage', 'model', 'tool'

# atributos gen_ai.* (convenciones semánticas de OpenTelemetry)
PROVIDER = 'gen_ai.provider.name'
OPERATION = 'gen_ai.operation.name'
REQUEST_MODEL = 'gen_ai.request.model'
RESPONSE_MODEL = 'gen_ai.response.model'
INPUT_TOKENS = 'gen_ai.usage.input_tokens'
OUTPUT_TOKENS = 'gen_ai.usage.output_tokens'
FINISH_REASONS = 'gen_ai.response.finish_reasons'
TOOL_NAME = 'gen_ai.tool.name'

TRACE_ID: ContextVar[str | None] = ContextVar('trace_id', default=None)
CURRENT_SPAN: ContextVar[str | None] = ContextVar('current_span', default=None)
STATS: ContextVar['RequestStats | None'] = ContextVar('request_stats', default=None)


class RequestStats:
    """Lo que consumió un pedido, sumado desde sus spans (puede haber spans en otros hilos del mismo pedido).

    Attributes:
        stage_ms: milisegundos por etapa (si una etapa se repite, se suman).
        model_calls: una entrada por llamada al modelo: model, operation, input, output, cost_usd.
    """

    def __init__(self):
        self.stage_ms: dict[str, float] = {}
        self.model_calls: list[dict] = []
        self._lock = threading.Lock()

    def add_stage(self, name: str, ms: float):
        with self._lock:
            self.stage_ms[name] = round(self.stage_ms.get(name, 0) + ms, 1)

    def add_model_call(self, call: dict):
        with self._lock:
            self.model_calls.append(call)

    @property
    def input_tokens(self) -> int:
        """Tokens de entrada de todas las llamadas (chat y embeddings)."""
        return sum(c['input'] for c in self.model_calls)

    @property
    def output_tokens(self) -> int:
        """Tokens de salida de todas las llamadas (incluye los de razonamiento)."""
        return sum(c['output'] for c in self.model_calls)

    @property
    def embedding_tokens(self) -> int:
        """Tokens de las llamadas de embeddings (la query de la búsqueda)."""
        return sum(c['input'] for c in self.model_calls if c['operation'] == 'embeddings')

    @property
    def unpriced_models(self) -> list[str]:
        """Modelos llamados que no tienen tarifa (ver backend/llm/pricing.py)."""
        return sorted({c['model'] for c in self.model_calls if c['cost_usd'] is None})

    @property
    def cost_usd(self) -> float | None:
        """Costo estimado del pedido; None si algún modelo llamado no tiene tarifa."""
        if self.unpriced_models:
            return None
        return round(sum(c['cost_usd'] for c in self.model_calls), 8)


class Span:
    """Un span en curso: sus atributos se pueden completar hasta que termina."""

    def __init__(self, name: str, kind: str, attributes: dict):
        self.name, self.kind, self.attributes = name, kind, attributes
        self.span_id = uuid.uuid4().hex[:16]
        self.parent_span_id = CURRENT_SPAN.get()

    def set(self, attributes: dict | None = None, **more):
        """Agrega atributos (los gen_ai.* van en el dict, porque tienen puntos)."""
        self.attributes.update(attributes or {}, **more)


def current_trace_id() -> str | None:
    """El trace_id del pedido en curso, o None fuera de un pedido."""
    return TRACE_ID.get()


@contextmanager
def trace(trace_id: str | None, collect: bool = False) -> Iterator[RequestStats | None]:
    """Marca el contexto de un pedido: todos sus eventos del log llevan el trace_id.

    Args:
        trace_id: el del pedido.
        collect: sumar la latencia por etapa, los tokens y el costo de sus spans.

    Yields:
        Las estadísticas del pedido si collect, o None.
    """
    stats = RequestStats() if collect else None
    tokens = TRACE_ID.set(trace_id), CURRENT_SPAN.set(None), STATS.set(stats)
    try:
        yield stats
    finally:
        STATS.reset(tokens[2])
        CURRENT_SPAN.reset(tokens[1])
        TRACE_ID.reset(tokens[0])


@contextmanager
def span(name: str, kind: str = STAGE, level: int | None = None, **attributes) -> Iterator[Span]:
    """Mide un bloque y emite un evento al terminar, con su duración, su estado y sus atributos.

    Si el bloque levanta una excepción, el evento va con status 'error' y error.type (la clase, sin el mensaje,
    que podría traer datos del pedido), y la excepción sigue su curso.

    Args:
        name: nombre del span (una etapa: 'classify'; una llamada: 'chat gpt-6-luna').
        kind: REQUEST, STAGE, MODEL o TOOL. Las etapas suman su duración al pedido (RequestStats.stage_ms), y
            las llamadas al modelo, sus tokens y su costo.
        level: nivel del evento; por defecto INFO dentro de un pedido y DEBUG fuera.
        **attributes: atributos iniciales (los gen_ai.* se pasan con **{...}).

    Yields:
        El span, para completar sus atributos.
    """
    s = Span(name, kind, dict(attributes))
    token = CURRENT_SPAN.set(s.span_id)
    started = time.perf_counter()
    status, error = 'ok', None
    try:
        yield s
    except BaseException as e:
        status, error = 'error', type(e).__name__
        raise
    finally:
        CURRENT_SPAN.reset(token)
        finish(s, round((time.perf_counter() - started) * 1000, 1), status, error, level)


def finish(s: Span, duration_ms: float, status: str, error: str | None, level: int | None):
    """Suma el span a las estadísticas del pedido y emite su evento."""
    stats = STATS.get()
    if s.kind == MODEL and INPUT_TOKENS in s.attributes:
        model = s.attributes.get(REQUEST_MODEL)
        n_in, n_out = s.attributes.get(INPUT_TOKENS) or 0, s.attributes.get(OUTPUT_TOKENS) or 0
        s.attributes['cost_usd'] = cost_usd(model, n_in, n_out)
        if stats is not None:
            stats.add_model_call({'model': model, 'operation': s.attributes.get(OPERATION), 'input': n_in,
                                  'output': n_out, 'cost_usd': s.attributes['cost_usd']})
    if s.kind == STAGE and stats is not None:
        stats.add_stage(s.name, duration_ms)
    trace_id = TRACE_ID.get()       # en el evento mismo, por si el registro se formatea fuera del contexto
    event = {'event': 'span', **({'trace_id': trace_id} if trace_id else {}), 'name': s.name, 'kind': s.kind,
             'span_id': s.span_id, 'parent_span_id': s.parent_span_id, 'duration_ms': duration_ms,
             'status': status, **({'error.type': error} if error else {}), 'attributes': s.attributes}
    if level is None:
        level = logging.INFO if trace_id else logging.DEBUG
    logger.log(level, 'span %s %s ms%s', s.name, duration_ms, f' ({status}: {error})' if error else '',
               extra={'span': event})


@contextmanager
def model_span(provider: str, operation: str, model: str) -> Iterator[Span]:
    """Span de una llamada al modelo, con los atributos gen_ai.* del pedido; los de la respuesta (tokens, motivo
    de fin, modelo de la respuesta) los completa quien llama.

    Args:
        provider: 'openai' o 'aws.bedrock'.
        operation: 'chat' o 'embeddings'.
        model: el modelo pedido (también el de la tarifa).
    """
    with span(f'{operation} {model}', MODEL, **{PROVIDER: provider, OPERATION: operation,
                                                 REQUEST_MODEL: model}) as s:
        yield s
