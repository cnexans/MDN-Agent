"""Acceso de solo lectura al índice de Chroma versionado.

El índice (data/chroma) se versiona en el repo para que el agente arranque sin volver a ingestar. Pero Chroma
escribe en chroma.sqlite3 cada vez que lo abre (una fila en la tabla acquire_write, su lock de escritura), aunque
solo consulte: abrirlo directamente dejaría el archivo versionado modificado en cada arranque de la API, y no
funciona si la carpeta es de solo lectura. Por eso quien solo consulta (la API, la evaluación, los barridos)
abre una copia de trabajo del índice en una carpeta temporal, una por proceso y por carpeta de origen, que se
borra al salir. Solo la ingesta (backend/rag/ingestion/ingestor.py) escribe en la carpeta versionada.
"""
import atexit
import shutil
import tempfile
import threading
from pathlib import Path

import chromadb
from chromadb.config import Settings

_lock = threading.Lock()
_clients: dict[Path, chromadb.ClientAPI] = {}


def read_only_client(persist_dir: str | Path) -> chromadb.ClientAPI:
    """Cliente de Chroma sobre una copia de trabajo de persist_dir, creada en el primer uso del proceso.

    Args:
        persist_dir: carpeta de Chroma versionada (por ejemplo data/chroma).

    Returns:
        El cliente. Lo que se escriba con él no llega a persist_dir.

    Raises:
        FileNotFoundError: si persist_dir no existe.
    """
    source = Path(persist_dir).resolve()
    with _lock:
        if source not in _clients:
            if not source.is_dir():
                raise FileNotFoundError(f'No existe el índice de Chroma en {source}')
            workdir = Path(tempfile.mkdtemp(prefix='mdn-chroma-'))
            atexit.register(shutil.rmtree, workdir, ignore_errors=True)
            copy = workdir / 'chroma'
            shutil.copytree(source, copy)
            _clients[source] = chromadb.PersistentClient(path=str(copy), settings=Settings(anonymized_telemetry=False))
        return _clients[source]
