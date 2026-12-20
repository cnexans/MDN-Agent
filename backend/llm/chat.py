"""Modelos de chat: texto libre (complete) o salida estructurada (generate, devuelve un objeto pydantic)."""
import threading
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

    def complete(self, system: str, user: str, history: list[dict] | None = None) -> str:
        """Genera una respuesta en texto libre.

        Args:
            system: instrucciones de sistema.
            user: mensaje del usuario.
            history: mensajes previos de la conversación, [{'role': 'user'|'assistant', 'content': str}].

        Returns:
            El texto de la respuesta.
        """
        raise NotImplementedError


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
        self._lock = threading.Lock()  # tokens_used se suma desde varios hilos en la evaluación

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
        self._count(resp)
        message = resp.choices[0].message
        if message.parsed is None:
            raise ValueError(f'El modelo no devolvió una respuesta válida: {message.refusal}')
        return message.parsed

    def complete(self, system: str, user: str, history: list[dict] | None = None) -> str:
        """Genera una respuesta en texto libre. Suma a tokens_used los tokens que informa la API."""
        messages = [{'role': 'system', 'content': system}]
        messages += [{'role': m['role'], 'content': m['content']} for m in history or []]
        messages.append({'role': 'user', 'content': user})
        resp = self.client.chat.completions.create(model=self.name, temperature=self.temperature, messages=messages)
        self._count(resp)
        return resp.choices[0].message.content or ''

    def _count(self, resp):
        """Suma los tokens de una respuesta de la API a tokens_used."""
        with self._lock:
            self.tokens_used += resp.usage.total_tokens
