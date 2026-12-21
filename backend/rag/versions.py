"""Versiones del RAG: nombre -> función que arma esa versión.

Cada versión se llama v<N>_<técnica> (v0_naive, v1_rerank, ...) y vive en su carpeta backend/rag/<nombre>/.
Cada una usa una versión del chunking (backend/rag/chunking/versions.py), que define su colección de Chroma.
La API la expone en /<vN>/predict (ver prefix), y evaluar.py, topk_sweep.py y plots.py la eligen con
--system <nombre>.

Cada versión expone:
    retriever.retrieve_many(questions, k) -> list[list[Chunk]]   recuperación en lote
    answer(question, chunks=None, history=None) -> Answer        respuesta con citas
    describe() -> dict                                           configuración y tokens consumidos
    k                                                            chunks que usa por defecto

Para sumar una versión nueva, se agrega su función a VERSIONS.
"""
import os

from backend.llm.chat import OpenAIChat
from backend.rag.embeddings import OpenAIEmbeddings
from backend.rag.ingestion.ingestor import default_collection_name
from backend.rag.retrieval import DenseRetriever
from backend.rag.v0_naive import NaiveRAG

EMBEDDING_MODEL = 'text-embedding-3-small'


def naive(name: str, generation_model: str, k: int, chroma_dir: str, collection: str | None) -> NaiveRAG:
    """Naive RAG sobre el chunking v0_headings: búsqueda densa en Chroma, top-k chunks en el prompt y el modelo
    de OpenAI dado con temperatura 0."""
    api_key = os.environ.get('OPENAI_API_KEY')
    collection = collection or default_collection_name(EMBEDDING_MODEL, 'v0_headings')
    retriever = DenseRetriever(OpenAIEmbeddings(EMBEDDING_MODEL, api_key), chroma_dir, collection, k)
    rag = NaiveRAG(retriever, OpenAIChat(generation_model, api_key, temperature=0), k)
    rag.name, rag.chunker = name, 'v0_headings'
    return rag


def build_v0_naive(k: int, chroma_dir: str = 'data/chroma', collection: str | None = None) -> NaiveRAG:
    """v0: naive RAG con gpt-4.1-mini."""
    return naive('v0_naive', 'gpt-4.1-mini', k, chroma_dir, collection)


def build_v1_naive_luna(k: int, chroma_dir: str = 'data/chroma', collection: str | None = None) -> NaiveRAG:
    """v1: el mismo naive RAG con gpt-6-luna, más nuevo y 3 a 4 veces más barato por token que gpt-4.1-mini."""
    return naive('v1_naive_luna', 'gpt-6-luna', k, chroma_dir, collection)


VERSIONS = {
    'v0_naive': build_v0_naive,
    'v1_naive_luna': build_v1_naive_luna,
}

DEFAULT_VERSION = 'v1_naive_luna'


def prefix(version: str) -> str:
    """Prefijo de rutas de una versión: 'v0_naive' -> 'v0'."""
    return version.split('_', 1)[0]
