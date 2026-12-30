"""Naive RAG: recupera los top-k chunks, los pone numerados en el prompt y el LLM responde citándolos.

Sin umbral de evidencia, sin reescritura de la query y sin reranking: es el baseline. El historial de
la conversación se le pasa al LLM, pero la búsqueda usa solo la pregunta actual.
"""
import re
from dataclasses import dataclass, field

from backend.llm.chat import ChatModel
from backend.observability import STAGE, span
from backend.rag.retrieval.dense import Chunk, DenseRetriever, filter_by_score

SYSTEM = """You answer questions about the MDN JavaScript Guide using only the numbered context below the question.
- Cite the context you use with its number in square brackets, for example [1] or [2][3].
- Answer in the same language as the question.
- If the context does not contain the answer, say that the documentation does not cover it."""

CITATION = re.compile(r'\[(\d+)\]')


@dataclass
class Answer:
    """Resultado de una consulta.

    Attributes:
        question: la pregunta.
        text: texto generado, con citas [n].
        chunks: chunks recuperados; la cita [n] es chunks[n-1].
        prompt: mensaje de usuario que se le mandó al LLM.
        usage: tokens de la generación según la API (input, cached, output, reasoning).
    """
    question: str
    text: str
    chunks: list[Chunk]
    prompt: str
    usage: dict = field(default_factory=dict)

    @property
    def citations(self) -> list[int]:
        """Números citados en la respuesta, sin repetir y en orden de aparición."""
        return list(dict.fromkeys(int(n) for n in CITATION.findall(self.text)))

    @property
    def valid_citations(self) -> bool:
        """True si todas las citas apuntan a un chunk recuperado (y hay al menos una)."""
        return bool(self.citations) and all(1 <= n <= len(self.chunks) for n in self.citations)


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    """Arma el mensaje con la pregunta y el contexto numerado.

    Args:
        question: la pregunta del usuario.
        chunks: chunks recuperados, en orden.

    Returns:
        El mensaje de usuario para el LLM.
    """
    context = '\n\n'.join(
        f'[{i}] {c.title}' + (f' > {c.heading}' if c.heading else '') + f'\n{c.text.strip()}'
        for i, c in enumerate(chunks, start=1)
    )
    return f'Question: {question}\n\nContext:\n{context or "(no relevant documentation was found)"}'


class NaiveRAG:
    """v0: recupera y genera en un solo paso."""
    name = 'v0_naive'

    def __init__(self, retriever: DenseRetriever, llm: ChatModel, k: int = 5, min_score: float | None = None):
        """Arma el pipeline.

        Args:
            retriever: recuperador de chunks.
            llm: modelo que redacta la respuesta.
            k: chunks que se ponen en el contexto.
            min_score: umbral de relevancia: se descartan los chunks con similitud menor. Si no queda
                ninguno, el modelo recibe el contexto vacío y debe decir que la documentación no lo cubre.
        """
        self.retriever = retriever
        self.llm = llm
        self.k = k
        self.min_score = min_score

    def describe(self) -> dict:
        """Configuración y consumo del sistema, para guardar junto con los resultados de una evaluación."""
        return {
            'system': self.name,
            'k': self.k,
            'min_score': self.min_score,
            'embedding_model': self.retriever.model.name,
            'generation_model': self.llm.name,
            'generation_temperature': getattr(self.llm, 'temperature', None),
            'chunker': getattr(self, 'chunker', None),
            'collection': self.retriever.collection_name,
            'tokens': {'embeddings': self.retriever.model.tokens_used, 'generation': self.llm.tokens_used},
        }

    def retrieve(self, question: str) -> list[Chunk]:
        """Los k chunks más similares a la pregunta que pasan el umbral de relevancia."""
        return filter_by_score(self.retriever.retrieve(question, self.k), self.min_score)

    def retrieve_many(self, questions: list[str]) -> list[list[Chunk]]:
        """retrieve para varias preguntas, con los embeddings en lote (para la evaluación)."""
        return [filter_by_score(chunks, self.min_score) for chunks in self.retriever.retrieve_many(questions, self.k)]

    def answer(self, question: str, chunks: list[Chunk] | None = None,
               history: list[dict] | None = None, context=None) -> Answer:
        """Responde una pregunta con citas a los chunks recuperados.

        Args:
            question: la pregunta del usuario.
            chunks: chunks ya recuperados con retrieve_many (la evaluación los recupera en lote). Si es None,
                los recupera con retrieve.
            history: mensajes previos de la conversación, que se le pasan al LLM antes de la pregunta.
            context: usuario, hilo y trace_id del pedido (ToolContext); el RAG no usa herramientas y lo ignora.

        Returns:
            La respuesta con los chunks usados y el prompt.
        """
        if chunks is None:
            with span('retrieve', STAGE) as s:
                chunks = self.retrieve(question)
                s.set(chunks=len(chunks))
        prompt = build_prompt(question, chunks)
        with span('generate', STAGE):
            text = self.llm.complete(SYSTEM, prompt, history)
        return Answer(question, text, chunks, prompt, getattr(self.llm, 'last_usage', {}))
