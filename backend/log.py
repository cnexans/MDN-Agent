"""Logging en dos formatos: texto con fecha, hora y colores por nivel (los scripts de línea de comandos), o JSON,
un evento por línea a la salida estándar (la API).

El formato lo elige LOG_FORMAT ('text' o 'json'); si no está, el que pide quien llama a setup_logging: la API usa
'json' y los scripts 'text'. En JSON, cada evento lleva el trace_id del pedido en curso (y el span_id, si está
dentro de un span), y los spans (backend/observability.py) van con sus atributos.
"""
import json
import logging
import os
import re
import sys
from datetime import datetime, timezone

from backend.observability import CURRENT_SPAN, TRACE_ID

RESET, DIM = '\033[0m', '\033[2m'
LEVEL_COLORS = {
    logging.DEBUG: '\033[36m',      # cian
    logging.INFO: '\033[32m',       # verde
    logging.WARNING: '\033[33m',    # amarillo
    logging.ERROR: '\033[31m',      # rojo
    logging.CRITICAL: '\033[1;31m', # rojo intenso
}
# por si una clave de API llega a un mensaje (por ejemplo, en el texto de un error del proveedor)
SECRET = re.compile(r'\b(sk-[A-Za-z0-9_-]{4})[A-Za-z0-9_-]{8,}')


class ColorFormatter(logging.Formatter):
    def __init__(self, use_color: bool):
        super().__init__(datefmt='%Y-%m-%d %H:%M:%S')
        self.use_color = use_color

    def format(self, record):
        asctime = self.formatTime(record, self.datefmt)
        level = f'{record.levelname:<8}'
        if self.use_color:
            asctime = f'{DIM}{asctime}{RESET}'
            level = f'{LEVEL_COLORS.get(record.levelno, "")}{level}{RESET}'
        out = f'{asctime} {level} {record.name}: {record.getMessage()}'
        if record.exc_info:
            out += '\n' + self.formatException(record.exc_info)
        return out


class JSONFormatter(logging.Formatter):
    """Un evento por línea: ts (UTC), level, logger, message, trace_id y span_id si hay, y los campos del span."""

    def format(self, record):
        event = {'ts': datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec='milliseconds'),
                 'level': record.levelname, 'logger': record.name, 'message': redact(record.getMessage())}
        trace_id, span_id = TRACE_ID.get(), CURRENT_SPAN.get()
        if trace_id:
            event['trace_id'] = trace_id
        if span_id:
            event['span_id'] = span_id
        event.update(getattr(record, 'span', {}))
        if record.exc_info:
            event['exception'] = redact(self.formatException(record.exc_info))
        return json.dumps(event, ensure_ascii=False, default=str)


def redact(text: str) -> str:
    """Tapa lo que parece una clave de API (sk-...), dejando los primeros caracteres."""
    return SECRET.sub(r'\1***', text)


def setup_logging(level=logging.INFO, default_format: str = 'text'):
    """Configura el logging del proceso.

    Args:
        level: nivel mínimo.
        default_format: 'text' o 'json', si LOG_FORMAT no está definida.

    Raises:
        ValueError: si LOG_FORMAT no es 'text' ni 'json'.
    """
    fmt = os.environ.get('LOG_FORMAT') or default_format
    if fmt not in ('text', 'json'):
        raise ValueError(f"LOG_FORMAT={fmt!r} inválido: use 'text' o 'json'")
    if fmt == 'json':
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JSONFormatter())
    else:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(ColorFormatter(handler.stream.isatty() and 'NO_COLOR' not in os.environ))
    logging.basicConfig(level=level, handlers=[handler], force=True)
    if fmt == 'json':   # los logs de uvicorn (arranque, accesos) también en JSON, por el handler de la raíz
        for name in ('uvicorn', 'uvicorn.error', 'uvicorn.access'):
            logging.getLogger(name).handlers.clear()
            logging.getLogger(name).propagate = True
    # openai/httpx registran cada pedido HTTP en INFO: con miles de lotes tapan el resto.
    for name in ('httpx', 'httpx2'):
        logging.getLogger(name).setLevel(logging.WARNING)
