"""Modelos de embeddings: reciben textos y devuelven un vector por texto."""
from abc import ABC, abstractmethod

import tiktoken
from openai import OpenAI

from backend.observability import INPUT_TOKENS, RESPONSE_MODEL, model_span


class EmbeddingModel(ABC):
    """Interfaz de un modelo de embeddings.

    Attributes:
        name: nombre del modelo.
        max_input_tokens: máximo de tokens por texto, o None si no tiene límite.
        tokens_used: tokens consumidos según la API, acumulados entre llamadas a embed.
    """
    name: str
    max_input_tokens: int | None = None
    tokens_used: int = 0

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Calcula los embeddings de una lista de textos.

        Args:
            texts: textos a embeber.

        Returns:
            Un vector por texto, en el mismo orden.
        """
        ...


class OpenAIEmbeddings(EmbeddingModel):
    """Embeddings de la API de OpenAI."""
    max_input_tokens = 8191

    def __init__(self, model: str = "text-embedding-3-small", api_key: str | None = None):
        """Crea el modelo sin conectarse todavía a la API.

        Args:
            model: nombre del modelo de OpenAI.
            api_key: clave de la API. Si es None, el cliente de OpenAI la toma de OPENAI_API_KEY.
        """
        self.name = model
        self.api_key = api_key
        self._client = None
        self._encoding = tiktoken.encoding_for_model(model)

    @property
    def client(self):
        """Cliente de OpenAI, creado en el primer uso: un dry run no necesita clave."""
        if self._client is None:
            self._client = OpenAI(api_key=self.api_key)
        return self._client

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Calcula los embeddings con la API de OpenAI.

        Args:
            texts: textos a embeber.

        Returns:
            Un vector por texto, en el mismo orden.

        Raises:
            AssertionError: si algún texto supera max_input_tokens. Se comprueba antes de llamar a la API.

        Suma a tokens_used los tokens que informa la API en la respuesta, y emite un span de la llamada
        (backend/observability.py) con esos tokens.
        """
        for tokens in self._encoding.encode_batch(texts, disallowed_special=()):
            assert len(tokens) <= self.max_input_tokens, \
                f'Texto de {len(tokens)} tokens: supera el máximo de {self.max_input_tokens} de {self.name}'
        with model_span('openai', 'embeddings', self.name) as s:
            resp = self.client.embeddings.create(input=texts, model=self.name)
            # en embeddings, total_tokens es la entrada (no hay salida)
            s.set({INPUT_TOKENS: resp.usage.total_tokens, RESPONSE_MODEL: getattr(resp, 'model', None)},
                  texts=len(texts))
        self.tokens_used += resp.usage.total_tokens
        return [data.embedding for data in resp.data]
