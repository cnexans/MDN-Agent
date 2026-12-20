"""Modelos de chat con salida estructurada: reciben un prompt y devuelven un objeto pydantic."""
from abc import ABC, abstractmethod
from typing import TypeVar

from openai import OpenAI
from pydantic import BaseModel

T = TypeVar('T', bound=BaseModel)


class ChatModel(ABC):
    """Interfaz de un modelo de chat con salida estructurada.

    Attributes:
        name: nombre del modelo.
        tokens_used: tokens (entrada + salida) consumidos según la API, acumulados entre llamadas.
    """
    name: str
    tokens_used: int = 0

    @abstractmethod
    def generate(self, system: str, user: str, schema: type[T]) -> T:
        """Genera una respuesta con la forma de schema.

        Args:
            system: instrucciones de sistema.
            user: mensaje del usuario.
            schema: modelo pydantic que define la salida.

        Returns:
            La respuesta, validada contra schema.
        """
        ...


class OpenAIChat(ChatModel):
    """Chat de la API de OpenAI con structured outputs."""

    def __init__(self, model: str = 'gpt-4.1-mini', api_key: str | None = None, temperature: float = 0.7):
        """Crea el modelo sin conectarse todavía a la API.

        Args:
            model: nombre del modelo de OpenAI.
            api_key: clave de la API. Si es None, el cliente de OpenAI la toma de OPENAI_API_KEY.
            temperature: temperatura de muestreo.
        """
        self.name = model
        self.api_key = api_key
        self.temperature = temperature
        self._client = None

    @property
    def client(self):
        """Cliente de OpenAI, creado en el primer uso: un dry run no necesita clave."""
        if self._client is None:
            self._client = OpenAI(api_key=self.api_key)
        return self._client

    def generate(self, system: str, user: str, schema: type[T]) -> T:
        """Genera una respuesta con la forma de schema, usando structured outputs.

        Suma a tokens_used los tokens que informa la API.

        Raises:
            ValueError: si el modelo no devuelve una respuesta válida (por ejemplo, si la rechaza).
        """
        resp = self.client.chat.completions.parse(
            model=self.name,
            temperature=self.temperature,
            messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
            response_format=schema,
        )
        self.tokens_used += resp.usage.total_tokens
        message = resp.choices[0].message
        if message.parsed is None:
            raise ValueError(f'El modelo no devolvió una respuesta válida: {message.refusal}')
        return message.parsed
