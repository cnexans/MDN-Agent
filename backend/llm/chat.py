"""Modelos de chat: texto libre (complete), salida estructurada (generate, devuelve un objeto pydantic) o
llamadas a herramientas (call_tools, solo OpenAI por ahora).

Un adaptador por proveedor (OpenAIChat, BedrockChat); create_chat('proveedor:modelo') elige el que corresponde.
Cada llamada a la API emite un span (backend/observability.py) con el modelo, los tokens y el motivo de fin.
"""
import logging
import os
import threading
from abc import ABC, abstractmethod
from typing import TypeVar

from openai import BadRequestError, OpenAI
from pydantic import BaseModel

from backend.observability import FINISH_REASONS, INPUT_TOKENS, OUTPUT_TOKENS, RESPONSE_MODEL, model_span

T = TypeVar('T', bound=BaseModel)

logger = logging.getLogger(__name__)


class ChatModel(ABC):
    """Interfaz de un modelo de chat con salida estructurada.

    Attributes:
        name: nombre del modelo.
        spec: 'proveedor:modelo' si se creó con create_chat.
        tokens_used: tokens (entrada + salida) consumidos según la API, acumulados entre llamadas.
        usage: el mismo consumo desglosado según la API: input (incluye cached), cached (entrada leída de
            caché), output (incluye reasoning) y reasoning (tokens de razonamiento, que se cobran como salida).
    """
    name: str
    spec: str = ''
    tokens_used: int = 0
    _thread: threading.local | None = None

    @property
    def last_usage(self) -> dict:
        """Consumo desglosado (como usage) de la última llamada hecha desde este hilo. La API atiende cada
        consulta en un hilo, así que sirve para informar los tokens de una consulta aunque haya otras en curso."""
        return dict(getattr(self._thread, 'usage', {}))

    def _set_last_usage(self, usage: dict):
        """Guarda el consumo de la llamada que se acaba de hacer, para last_usage."""
        if self._thread is None:
            self._thread = threading.local()
        self._thread.usage = usage

    @abstractmethod
    def generate(self, system: str, user: str, schema: type[T], history: list[dict] | None = None) -> T:
        """Genera una respuesta con la forma de schema.

        Args:
            system: instrucciones de sistema.
            user: mensaje del usuario.
            schema: modelo pydantic que define la salida.
            history: mensajes previos de la conversación, [{'role': 'user'|'assistant', 'content': str}].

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

    def call_tools(self, system: str, messages: list[dict], tools: list[dict]) -> dict:
        """Un paso de un loop de herramientas: el modelo responde o pide llamar herramientas.

        Args:
            system: instrucciones de sistema.
            messages: la conversación en el formato de chat de OpenAI, con los pedidos de herramientas
                (role 'assistant' con tool_calls) y sus resultados (role 'tool') de los pasos anteriores.
            tools: herramientas disponibles: {'name', 'description', 'parameters' (JSON schema)}.

        Returns:
            {'content': texto de la respuesta, 'tool_calls': [{'id', 'name', 'arguments' (JSON sin validar)}]}.
        """
        raise NotImplementedError


def chat_messages(system: str, user: str, history: list[dict] | None = None) -> list[dict]:
    """Mensajes de chat: el de sistema, el historial y el del usuario."""
    return [{'role': 'system', 'content': system},
            *({'role': m['role'], 'content': m['content']} for m in history or []),
            {'role': 'user', 'content': user}]


class OpenAIChat(ChatModel):
    """Chat de la API de OpenAI con structured outputs."""

    def __init__(self, model: str = 'gpt-6-luna', api_key: str | None = None, temperature: float = 0.7,
                 max_tokens: int | None = None):
        """Crea el modelo sin conectarse todavía a la API.

        Args:
            model: nombre del modelo de OpenAI.
            api_key: clave de la API. Si es None, el cliente de OpenAI la toma de OPENAI_API_KEY.
            temperature: temperatura de muestreo.
            max_tokens: tope de tokens de salida (max_completion_tokens, incluye el razonamiento). Si es None no
                se manda y el tope es el del modelo.
        """
        self.name = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = None
        self._lock = threading.Lock()  # tokens_used se suma desde varios hilos en la evaluación
        self.usage = {'input': 0, 'cached': 0, 'output': 0, 'reasoning': 0}
        self._no_temperature = False

    @property
    def client(self):
        """Cliente de OpenAI, creado en el primer uso: un dry run no necesita clave."""
        if self._client is None:
            self._client = OpenAI(api_key=self.api_key)
        return self._client

    def generate(self, system: str, user: str, schema: type[T], history: list[dict] | None = None) -> T:
        """Genera una respuesta con la forma de schema, usando structured outputs.

        Suma a tokens_used los tokens que informa la API.

        Raises:
            ValueError: si el modelo no devuelve una respuesta válida (por ejemplo, si la rechaza).
        """
        resp = self._call(self.client.chat.completions.parse, response_format=schema,
                          messages=chat_messages(system, user, history))
        self._count(resp)
        message = resp.choices[0].message
        if message.parsed is None:
            raise ValueError(f'El modelo no devolvió una respuesta válida: {message.refusal}')
        return message.parsed

    def complete(self, system: str, user: str, history: list[dict] | None = None) -> str:
        """Genera una respuesta en texto libre. Suma a tokens_used los tokens que informa la API."""
        resp = self._call(self.client.chat.completions.create, messages=chat_messages(system, user, history))
        self._count(resp)
        return resp.choices[0].message.content or ''

    def call_tools(self, system: str, messages: list[dict], tools: list[dict]) -> dict:
        """Un paso de un loop de herramientas con function calling. Suma a tokens_used los tokens de la API.

        Va con reasoning_effort='none': en Chat Completions, los modelos de razonamiento (gpt-6-luna) rechazan
        las herramientas con el razonamiento por defecto.
        """
        resp = self._call(self.client.chat.completions.create, reasoning_effort='none',
                          messages=[{'role': 'system', 'content': system}, *messages],
                          tools=[{'type': 'function', 'function': t} for t in tools])
        self._count(resp)
        message = resp.choices[0].message
        return {'content': message.content or '',
                'tool_calls': [{'id': c.id, 'name': c.function.name, 'arguments': c.function.arguments}
                               for c in message.tool_calls or []]}

    def _call(self, method, **kwargs):
        """Llama a la API dentro de un span de la llamada (con los tokens, el motivo de fin y el modelo de la
        respuesta, según la API)."""
        with model_span('openai', 'chat', self.name) as s:
            resp = self._call_with_temperature(method, **kwargs)
            u = resp.usage
            s.set({INPUT_TOKENS: getattr(u, 'prompt_tokens', 0) or 0,
                   OUTPUT_TOKENS: getattr(u, 'completion_tokens', 0) or 0,
                   FINISH_REASONS: [getattr(c, 'finish_reason', None) for c in resp.choices],
                   RESPONSE_MODEL: getattr(resp, 'model', None)})
            return resp

    def _call_with_temperature(self, method, **kwargs):
        """Llama a la API con la temperatura configurada. Si el modelo no acepta 'temperature' (algunos modelos
        de razonamiento solo admiten la de por defecto), reintenta sin ella y ya no la manda más."""
        if self.max_tokens is not None:
            kwargs['max_completion_tokens'] = self.max_tokens
        if self.temperature is not None and not self._no_temperature:
            try:
                return method(model=self.name, temperature=self.temperature, **kwargs)
            except BadRequestError as e:
                if 'temperature' not in str(e):
                    raise
                logger.warning('%s no acepta temperature=%s: se usa la de por defecto del modelo', self.name,
                               self.temperature)
                self._no_temperature = True
        return method(model=self.name, **kwargs)

    def _count(self, resp):
        """Suma los tokens de una respuesta de la API a tokens_used."""
        u = resp.usage
        cached = getattr(getattr(u, 'prompt_tokens_details', None), 'cached_tokens', None) or 0
        reasoning = getattr(getattr(u, 'completion_tokens_details', None), 'reasoning_tokens', None) or 0
        call = {'input': getattr(u, 'prompt_tokens', 0) or 0, 'cached': cached,
                'output': getattr(u, 'completion_tokens', 0) or 0, 'reasoning': reasoning}
        with self._lock:
            self.tokens_used += u.total_tokens
            for key, n in call.items():
                self.usage[key] += n
        self._set_last_usage(call)


class BedrockChat(ChatModel):
    """Chat de Amazon Bedrock con la API Converse: un mismo cliente para Claude, Nova, Llama, Mistral...

    La salida estructurada se pide como una herramienta obligatoria cuyo input tiene el JSON schema de la
    clase pydantic. Las credenciales las toma boto3 (AWS_BEARER_TOKEN_BEDROCK o el perfil de AWS).
    """

    def __init__(self, model: str, region: str | None = None, temperature: float = 0.7, max_tokens: int = 2048):
        """Crea el modelo sin conectarse todavía a la API.

        Args:
            model: id del modelo o perfil de inferencia de Bedrock (por ejemplo global.anthropic.claude-sonnet-4-6).
            region: región de AWS. Si es None, AWS_REGION o us-east-1.
            temperature: temperatura de muestreo.
            max_tokens: tope de tokens de salida.
        """
        self.name = model
        self.region = region
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = None
        self._lock = threading.Lock()

    @property
    def client(self):
        """Cliente de bedrock-runtime, creado en el primer uso."""
        if self._client is None:
            import boto3
            self._client = boto3.client('bedrock-runtime', region_name=self.region or os.environ.get('AWS_REGION', 'us-east-1'))
        return self._client

    def _converse(self, system: str, messages: list[dict], **extra) -> dict:
        with model_span('aws.bedrock', 'chat', self.name) as s:
            resp = self.client.converse(
                modelId=self.name, system=[{'text': system}], messages=messages,
                inferenceConfig={'temperature': self.temperature, 'maxTokens': self.max_tokens}, **extra)
            s.set({INPUT_TOKENS: resp['usage'].get('inputTokens', 0), OUTPUT_TOKENS: resp['usage'].get('outputTokens', 0),
                   FINISH_REASONS: [resp.get('stopReason')]})
        with self._lock:
            self.tokens_used += resp['usage']['totalTokens']
        self._set_last_usage({'input': resp['usage'].get('inputTokens', 0), 'cached': 0,
                              'output': resp['usage'].get('outputTokens', 0), 'reasoning': 0})
        return resp

    def generate(self, system: str, user: str, schema: type[T], history: list[dict] | None = None) -> T:
        """Genera una respuesta con la forma de schema, forzando una herramienta con ese input.

        Raises:
            ValueError: si el modelo no usa la herramienta.
        """
        tool = {'toolSpec': {'name': 'answer', 'description': 'Return the answer in this structure.',
                             'inputSchema': {'json': schema.model_json_schema()}}}
        messages = [{'role': m['role'], 'content': [{'text': m['content']}]} for m in history or []]
        resp = self._converse(system, [*messages, {'role': 'user', 'content': [{'text': user}]}],
                              toolConfig={'tools': [tool], 'toolChoice': {'tool': {'name': 'answer'}}})
        for block in resp['output']['message']['content']:
            if 'toolUse' in block:
                return schema.model_validate(block['toolUse']['input'])
        raise ValueError(f'El modelo no devolvió una respuesta estructurada (stopReason={resp.get("stopReason")})')

    def complete(self, system: str, user: str, history: list[dict] | None = None) -> str:
        """Genera una respuesta en texto libre."""
        messages = [{'role': m['role'], 'content': [{'text': m['content']}]} for m in history or []]
        messages.append({'role': 'user', 'content': [{'text': user}]})
        resp = self._converse(system, messages)
        return ''.join(b.get('text', '') for b in resp['output']['message']['content'])


PROVIDERS = {
    'openai': lambda model, temperature, max_tokens: OpenAIChat(model, temperature=temperature, max_tokens=max_tokens),
    'bedrock': lambda model, temperature, max_tokens: BedrockChat(model, temperature=temperature,
                                                                  **({'max_tokens': max_tokens} if max_tokens else {})),
}


def create_chat(spec: str, temperature: float = 0, max_tokens: int | None = None) -> ChatModel:
    """Crea un modelo de chat a partir de 'proveedor:modelo'.

    Args:
        spec: por ejemplo 'openai:gpt-6.1-terra' o 'bedrock:global.anthropic.claude-sonnet-4-6'.
        temperature: temperatura de muestreo.
        max_tokens: tope de tokens de salida. Si es None, el del proveedor (OpenAI: el del modelo; Bedrock: 2048).

    Returns:
        El modelo. Su name es el spec completo, para distinguir el mismo modelo en dos proveedores.

    Raises:
        ValueError: si el spec no tiene proveedor o el proveedor no existe.
    """
    provider, sep, model = spec.partition(':')
    if not sep or not model or provider not in PROVIDERS:
        raise ValueError(f'Modelo {spec!r} inválido: use "proveedor:modelo" con proveedor en {list(PROVIDERS)}')
    chat = PROVIDERS[provider](model, temperature, max_tokens)
    chat.spec = spec
    return chat
