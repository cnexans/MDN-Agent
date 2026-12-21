"""Métricas de RAGAS (https://docs.ragas.io) sobre las respuestas de una corrida de evaluación.

Con un LLM como juez, sin respuestas de referencia escritas a mano para las dos primeras:
    ragas_faithfulness       qué fracción de las afirmaciones de la respuesta se apoya en los chunks recuperados
    ragas_answer_relevancy   cuánto responde la respuesta a lo que se preguntó (preguntas que el LLM
                             genera desde la respuesta, comparadas con la original por embeddings)
Con la respuesta esperada del dataset como referencia:
    ragas_context_precision  si los chunks útiles para la respuesta esperada quedaron arriba en el ranking
    ragas_context_recall     qué fracción de la respuesta esperada se puede sostener con los chunks recuperados

El juez se da como "proveedor:modelo". RAGAS arma su propio cliente, así que por ahora el único proveedor
soportado es openai; el panel de jueces de evaluar.py sí acepta cualquier proveedor de create_chat.

faithfulness se calcula para todas las preguntas. Las otras tres solo para las que tienen chunks
esperados: en fuera_de_dominio la respuesta correcta es no responder, y answer_relevancy la castigaría.
"""
import asyncio
import logging

import httpx
from openai import AsyncOpenAI
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, ContextPrecisionWithReference, ContextRecall, Faithfulness

from evaluacion.metrics import RAGAS_COLUMNS

logger = logging.getLogger(__name__)



class RagasScorer:
    """Calcula las métricas de RAGAS con modelos de OpenAI y cuenta los tokens que informa la API."""

    def __init__(self, spec: str, embedding_model: str, api_key: str | None = None, concurrency: int = 8):
        """Arma el juez y las métricas.

        Args:
            spec: LLM juez de RAGAS, "proveedor:modelo".
            embedding_model: modelo de embeddings para answer_relevancy.
            api_key: clave de OpenAI. Si es None, la toma de OPENAI_API_KEY.
            concurrency: preguntas evaluadas a la vez.

        Raises:
            ValueError: si el proveedor no es openai.
        """
        provider, _, model = spec.partition(':')
        if provider != 'openai' or not model:
            raise ValueError(f'RAGAS: {spec!r} no soportado; por ahora solo "openai:<modelo>"')
        self.spec, self.model = spec, model
        self.embedding_model, self.concurrency = embedding_model, concurrency
        self.api_key = api_key
        self.tokens_used = 0

    async def _count_tokens(self, response: httpx.Response):
        """Suma los tokens de cada respuesta de la API (chat y embeddings informan 'usage')."""
        await response.aread()
        try:
            self.tokens_used += (response.json().get('usage') or {}).get('total_tokens', 0)
        except ValueError:
            pass

    def _metrics(self, client: AsyncOpenAI) -> dict:
        """Las cuatro métricas, con el cliente de esta corrida."""
        llm = llm_factory(self.model, client=client, max_tokens=8192)   # el tope por defecto corta faithfulness
        embeddings = OpenAIEmbeddings(client=client, model=self.embedding_model)
        return {
            'ragas_faithfulness': Faithfulness(llm=llm),
            'ragas_answer_relevancy': AnswerRelevancy(llm=llm, embeddings=embeddings),
            'ragas_context_precision': ContextPrecisionWithReference(llm=llm),
            'ragas_context_recall': ContextRecall(llm=llm),
        }

    async def _score_one(self, metrics: dict, question: dict, answer: str, contexts: list[str]) -> dict:
        """Métricas de una pregunta; una métrica que falla queda en None y no corta la corrida."""
        calls = {'ragas_faithfulness': lambda m: m.ascore(user_input=question['pregunta'], response=answer,
                                                          retrieved_contexts=contexts)}
        if question.get('chunk_ids'):
            reference = question['respuesta_esperada']
            calls.update({
                'ragas_answer_relevancy': lambda m: m.ascore(user_input=question['pregunta'], response=answer),
                'ragas_context_precision': lambda m: m.ascore(user_input=question['pregunta'], reference=reference,
                                                              retrieved_contexts=contexts),
                'ragas_context_recall': lambda m: m.ascore(user_input=question['pregunta'], reference=reference,
                                                           retrieved_contexts=contexts),
            })
        names = list(calls)
        results = await asyncio.gather(*(calls[n](metrics[n]) for n in names), return_exceptions=True)
        scores = {}
        for name, result in zip(names, results):
            if isinstance(result, Exception):
                logger.warning('%s %s: %s', question['id'], name, result)
                scores[name] = None
            else:
                scores[name] = None if result.value is None else round(float(result.value), 4)
        return scores

    async def _score_all(self, items) -> list[dict]:
        async with httpx.AsyncClient(timeout=120, event_hooks={'response': [self._count_tokens]}) as http:
            metrics = self._metrics(AsyncOpenAI(api_key=self.api_key, http_client=http))
            semaphore = asyncio.Semaphore(self.concurrency)

            async def bounded(item):
                async with semaphore:
                    return await self._score_one(metrics, *item)

            return await asyncio.gather(*(bounded(item) for item in items))

    def score(self, items: list[tuple[dict, str, list[str]]]) -> list[dict]:
        """Calcula las métricas para varias preguntas.

        Args:
            items: (pregunta del dataset, respuesta del sistema, textos de los chunks recuperados) por pregunta.

        Returns:
            Un dict de métricas por pregunta, en el mismo orden (None donde no aplica o falló).
        """
        return asyncio.run(self._score_all(items))

    def describe(self) -> dict:
        """Configuración, para guardar junto con la corrida."""
        return {'judge': self.spec, 'embedding_model': self.embedding_model, 'metrics': list(RAGAS_COLUMNS)}
