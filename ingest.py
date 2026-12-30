"""Ingesta del TP. Se corre desde la raíz del repo:

    python ingest.py [path] [opciones]

[path] es un documento (un index.md) o una carpeta del corpus; si es una carpeta, procesa cada
documento que contiene. Por defecto es CORPUS_DIR (.env.example: la JavaScript Guide, files/en-us/web/javascript/guide). Las demás opciones se pasan al pipeline (python -m backend.rag.ingestion.main --help),
por ejemplo:

    python ingest.py                                # la JavaScript Guide
    python ingest.py files                          # todo MDN
    python ingest.py files/en-us/web/css --dry-run  # solo métricas de una carpeta
    python ingest.py files --step chunk             # solo el CSV de chunks
"""
import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from backend.config import load_settings
from backend.log import setup_logging
from backend.rag.ingestion import main as rag

REPO_ROOT = Path(__file__).resolve().parent


def pattern_for(path: str) -> str:
    """Convierte una ruta en el glob que espera load_dataset ('./files/...').

    Args:
        path: documento o carpeta, dentro del directorio actual.

    Returns:
        El glob de los markdown de la carpeta, o la ruta del documento.

    Raises:
        ValueError: si la ruta está fuera del directorio actual.
    """
    resolved = Path(path).resolve()
    relative = Path(os.path.relpath(resolved)).as_posix()
    if relative.startswith('..'):
        raise ValueError(f'{path} está fuera del directorio actual: corré ingest.py desde la raíz del repo')
    return f'./{relative}/**/*.md' if resolved.is_dir() else f'./{relative}'


def main(argv=None):
    """Lee la ruta y corre el pipeline sobre esos documentos.

    Args:
        argv: argumentos. Si es None, usa sys.argv.
    """
    load_dotenv(REPO_ROOT / '.env')
    corpus_dir = load_settings().corpus_dir
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('path', nargs='?', default=corpus_dir,
                        help=f'documento o carpeta del corpus (por defecto CORPUS_DIR, {corpus_dir})')
    args, rest = parser.parse_known_args(argv)
    if not Path(args.path).exists():
        parser.error(f'no existe {args.path}')
    rag.main(['--pattern', pattern_for(args.path), *rest])


if __name__ == '__main__':
    setup_logging()
    main()
