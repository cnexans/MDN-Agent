"""Sistemas RAG que se pueden evaluar (evaluar.py, topk_sweep.py): nombre -> función que arma el sistema.

Cada sistema expone:
    retriever.retrieve_many(questions, k) -> list[list[Chunk]]   recuperación en lote
    answer(question, chunks) -> Answer                           respuesta con citas a esos chunks
    describe() -> dict                                           configuración y tokens consumidos
    k                                                            chunks que usa por defecto

Para sumar un sistema nuevo (híbrido, con reranking, ...), se agrega su función a SYSTEMS.
"""
import os

from backend.llm.chat import OpenAIChat
from backend.rag.embeddings import OpenAIEmbeddings
from backend.rag.naive import NaiveRAG
from backend.rag.retrieval import DenseRetriever

EMBEDDING_MODEL = 'text-embedding-3-small'
GENERATION_MODEL = 'gpt-4.1-mini'


def build_naive(k: int, chroma_dir: str = 'data/chroma', collection: str | None = None) -> NaiveRAG:
    """Naive RAG: búsqueda densa en Chroma y gpt-4.1-mini con temperatura 0."""
    api_key = os.environ.get('OPENAI_API_KEY')
    retriever = DenseRetriever(OpenAIEmbeddings(EMBEDDING_MODEL, api_key), chroma_dir, collection, k)
    return NaiveRAG(retriever, OpenAIChat(GENERATION_MODEL, api_key, temperature=0), k)


SYSTEMS = {
    'naive': build_naive,
}
