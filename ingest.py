"""Ingesta del TP. Se corre desde la raíz del repo:

    python ingest.py [ruta] [opciones]

[ruta] es un documento (un index.md) o una carpeta del corpus; si es una carpeta, procesa cada
documento que contiene. Por defecto es la JavaScript Guide (files/en-us/web/javascript/guide). Las demás opciones se pasan al pipeline (python -m backend.rag.main --help),
por ejemplo:

    python ingest.py                                # la JavaScript Guide
    python ingest.py files                          # todo MDN
    python ingest.py files/en-us/web/css --dry-run  # solo métricas de una carpeta
    python ingest.py files --step chunk             # solo el CSV de chunks
"""
import argparse
import os
from pathlib import Path

from backend.log import setup_logging
from backend.rag import main as rag

DEFAULT_RUTA = 'files/en-us/web/javascript/guide'


def pattern_for(ruta: str) -> str:
    """Convierte una ruta en el glob que espera load_dataset ('./files/...').

    Args:
        ruta: documento o carpeta, dentro del directorio actual.

    Returns:
        El glob de los markdown de la carpeta, o la ruta del documento.

    Raises:
        ValueError: si la ruta está fuera del directorio actual.
    """
    path = Path(ruta).resolve()
    relative = Path(os.path.relpath(path)).as_posix()
    if relative.startswith('..'):
        raise ValueError(f'{ruta} está fuera del directorio actual: corré ingest.py desde la raíz del repo')
    return f'./{relative}/**/*.md' if path.is_dir() else f'./{relative}'


def main(argv=None):
    """Lee la ruta y corre el pipeline sobre esos documentos.

    Args:
        argv: argumentos. Si es None, usa sys.argv.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('ruta', nargs='?', default=DEFAULT_RUTA,
                        help=f'documento o carpeta del corpus (por defecto {DEFAULT_RUTA})')
    args, rest = parser.parse_known_args(argv)
    if not Path(args.ruta).exists():
        parser.error(f'no existe {args.ruta}')
    rag.main(['--pattern', pattern_for(args.ruta), *rest])


if __name__ == '__main__':
    setup_logging()
    main()
