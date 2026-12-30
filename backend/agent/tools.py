"""Herramientas de tickets del agente: contratos validados con Pydantic y ejecución controlada.

Los nombres y argumentos son los de la consigna del TP:
    crear_ticket(pregunta, contexto_recuperado)   abre un ticket (idempotente); sin aprobación humana
    consultar_estado_ticket(ticket_id)            solo lectura; solo tickets del usuario que pide
    escalar_ticket(ticket_id, motivo)             modifica el estado; solo tickets propios en estado 'abierto'

Reglas:
- Los argumentos (los que emitiría el modelo) se validan antes de ejecutar. Un error vuelve como resultado
  ({'error', 'code'}), no como excepción que corta el pedido.
- El usuario, el hilo y el trace_id no son argumentos: los pasa el código, a partir del pedido.
- Cada invocación queda registrada en el log como un span (backend/observability.py): herramienta, argumentos
  validados, resultado (o código de error), duración y trace_id.

Por ahora las invocan los endpoints de tickets de la API (para probarlas); el agente las va a usar igual.
"""
import json
import logging
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, Field, ValidationError

from backend.db import tickets
from backend.observability import OPERATION, TOOL, TOOL_NAME, current_trace_id, span, trace

logger = logging.getLogger(__name__)


class CreateTicketArgs(BaseModel):
    """Argumentos de crear_ticket."""
    pregunta: str = Field(min_length=1, max_length=4_000)
    contexto_recuperado: list[dict] = Field(default=[], max_length=50)


class TicketStatusArgs(BaseModel):
    """Argumentos de consultar_estado_ticket."""
    ticket_id: int = Field(gt=0)


class EscalateTicketArgs(BaseModel):
    """Argumentos de escalar_ticket."""
    ticket_id: int = Field(gt=0)
    motivo: str = Field(min_length=3, max_length=500)


@dataclass
class ToolContext:
    """Lo que pone el código, nunca el modelo.

    Attributes:
        db: ruta de tickets.db.
        user: el usuario del pedido (campo user).
        thread_id: el hilo de conversación del pedido, si hay.
        trace_id: el pedido.
    """
    db: str
    user: str
    thread_id: str | None = None
    trace_id: str | None = None


def check_status(ctx: ToolContext, args: TicketStatusArgs) -> dict:
    """consultar_estado_ticket: un ticket ajeno responde igual que uno inexistente."""
    ticket = tickets.get_ticket(ctx.db, ctx.user, args.ticket_id)
    return {'ticket': ticket} if ticket else {'error': tickets.NOT_FOUND, 'code': 'not_found'}


TOOLS: dict[str, tuple[type[BaseModel], Callable[[ToolContext, BaseModel], dict]]] = {
    'crear_ticket': (CreateTicketArgs, lambda ctx, a: tickets.create_ticket(
        ctx.db, ctx.user, a.pregunta, a.contexto_recuperado, ctx.thread_id, ctx.trace_id)),
    'consultar_estado_ticket': (TicketStatusArgs, check_status),
    'escalar_ticket': (EscalateTicketArgs, lambda ctx, a: tickets.escalate_ticket(
        ctx.db, ctx.user, a.ticket_id, a.motivo)),
}


def execute_tool(name: str, arguments: dict, ctx: ToolContext) -> dict:
    """Valida los argumentos y ejecuta la herramienta con el usuario que pone el código.

    Args:
        name: nombre de la herramienta (ver TOOLS).
        arguments: argumentos sin validar.
        ctx: usuario, hilo, trace_id y base.

    Returns:
        El resultado de la herramienta, o {'error', 'code'} si la herramienta no existe ('unknown_tool') o los
        argumentos son inválidos ('invalid_args', con el detalle).
    """
    # fuera de un pedido de la API (por ejemplo, en los tests), el span lleva igual el trace_id del contexto
    with (nullcontext() if current_trace_id() or not ctx.trace_id else trace(ctx.trace_id)), \
            span(f'execute_tool {name}', TOOL, level=logging.INFO,
                 **{OPERATION: 'execute_tool', TOOL_NAME: name}, user=ctx.user, thread_id=ctx.thread_id) as s:
        validated = None
        if name not in TOOLS:
            result = {'error': f'Herramienta desconocida: {name}', 'code': 'unknown_tool'}
        else:
            schema, run = TOOLS[name]
            try:
                args = schema.model_validate(arguments)
                validated = args.model_dump()
                result = run(ctx, args)
            except ValidationError as err:
                result = {'error': 'Argumentos inválidos', 'code': 'invalid_args',
                          'detail': err.errors(include_url=False, include_context=False)}
        s.set(arguments=validated, result=json.loads(json.dumps(result, ensure_ascii=False, default=str)),
              **({'error.code': result['code']} if 'error' in result else {}))
    return result
