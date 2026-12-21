"""Versiones del chunking: nombre -> función que parte los documentos en chunks.

Cada versión se llama v<N>_<estrategia> (v0_headings, ...) y vive en su carpeta backend/rag/chunking/<nombre>/.
Recibe el DataFrame de documentos (load_dataset + enrich_dataset) y devuelve una fila por chunk, con las
columnas del documento más 'doc_id', 'chunk_id' (posición dentro del documento), 'heading', 'level' y 'text'.

Cada versión escribe su propio CSV (csv_path) y su propia colección de Chroma (ver default_collection_name
en backend/rag/ingestion/ingestor.py), así que se pueden comparar sin pisarse. Cada versión del RAG
(backend/rag/versions.py) dice qué chunking usa.
"""
from pathlib import Path

from backend.rag.chunking.v0_headings import chunk as chunk_v0_headings

CHUNKERS = {
    'v0_headings': chunk_v0_headings,
}

DEFAULT_CHUNKER = 'v0_headings'


def csv_path(chunker: str) -> Path:
    """CSV de chunks de una versión: data/chunks/<versión>/chunks.csv."""
    return Path('data/chunks') / chunker / 'chunks.csv'
