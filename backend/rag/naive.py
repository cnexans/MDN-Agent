"""Naive RAG: recupera los top-k chunks, los pone numerados en el prompt y el LLM responde citándolos.

Sin umbral de evidencia, sin reescritura de la query y sin reranking: es el baseline.
"""
import re
from dataclasses import dataclass

from backend.llm.chat import ChatModel
from backend.rag.retriever import Chunk, DenseRetriever

SYSTEM = """You answer questions about the MDN JavaScript Guide using only the numbered context below the question.
- Cite the context you use with its number in square brackets, for example [1] or [2][3].
- Answer in the same language as the question.
- If the context does not contain the answer, say that the documentation does not cover it."""

CITATION = re.compile(r'\[(\d+)\]')


@dataclass
class Respuesta:
    """Resultado de una consulta.

    Attributes:
        pregunta: la pregunta.
        respuesta: texto generado, con citas [n].
        chunks: chunks recuperados; la cita [n] es chunks[n-1].
        prompt: mensaje de usuario que se le mandó al LLM.
    """
    pregunta: str
    respuesta: str
    chunks: list[Chunk]
    prompt: str

    @property
    def citas(self) -> list[int]:
        """Números citados en la respuesta, sin repetir y en orden de aparición."""
        return list(dict.fromkeys(int(n) for n in CITATION.findall(self.respuesta)))

    @property
    def citas_validas(self) -> bool:
        """True si todas las citas apuntan a un chunk recuperado (y hay al menos una)."""
        return bool(self.citas) and all(1 <= n <= len(self.chunks) for n in self.citas)


def build_prompt(pregunta: str, chunks: list[Chunk]) -> str:
    """Arma el mensaje con la pregunta y el contexto numerado.

    Args:
        pregunta: la pregunta del usuario.
        chunks: chunks recuperados, en orden.

    Returns:
        El mensaje de usuario para el LLM.
    """
    context = '\n\n'.join(
        f'[{i}] {c.title}' + (f' > {c.heading}' if c.heading else '') + f'\n{c.text.strip()}'
        for i, c in enumerate(chunks, start=1)
    )
    return f'Question: {pregunta}\n\nContext:\n{context}'


class NaiveRAG:
    """Recupera y genera en un solo paso."""

    def __init__(self, retriever: DenseRetriever, llm: ChatModel, k: int = 5):
        """Arma el pipeline.

        Args:
            retriever: recuperador de chunks.
            llm: modelo que redacta la respuesta.
            k: chunks que se ponen en el contexto.
        """
        self.retriever = retriever
        self.llm = llm
        self.k = k

    def responder(self, pregunta: str, chunks: list[Chunk] | None = None) -> Respuesta:
        """Responde una pregunta con citas a los chunks recuperados.

        Args:
            pregunta: la pregunta del usuario.
            chunks: chunks ya recuperados (la evaluación los recupera en lote). Si es None, los recupera.

        Returns:
            La respuesta con los chunks usados y el prompt.
        """
        if chunks is None:
            chunks = self.retriever.recuperar(pregunta, self.k)
        prompt = build_prompt(pregunta, chunks)
        return Respuesta(pregunta, self.llm.complete(SYSTEM, prompt), chunks, prompt)
