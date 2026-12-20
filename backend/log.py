"""Logging con fecha y hora, y colores por nivel cuando la salida es una terminal."""
import logging
import os
import sys

RESET, DIM = '\033[0m', '\033[2m'
LEVEL_COLORS = {
    logging.DEBUG: '\033[36m',      # cian
    logging.INFO: '\033[32m',       # verde
    logging.WARNING: '\033[33m',    # amarillo
    logging.ERROR: '\033[31m',      # rojo
    logging.CRITICAL: '\033[1;31m', # rojo intenso
}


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


def setup_logging(level=logging.INFO):
    handler = logging.StreamHandler(sys.stderr)
    use_color = handler.stream.isatty() and 'NO_COLOR' not in os.environ
    handler.setFormatter(ColorFormatter(use_color))
    logging.basicConfig(level=level, handlers=[handler], force=True)
    # openai/httpx registran cada pedido HTTP en INFO: con miles de lotes tapan el resto.
    for name in ('httpx', 'httpx2'):
        logging.getLogger(name).setLevel(logging.WARNING)
