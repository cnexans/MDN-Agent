"""Configuración del sistema: se lee de las variables de entorno y se valida al arrancar (fail fast).

Los valores están en .env.example, que define todo salvo las credenciales: copiado a .env y completadas las claves,
reproduce la configuración evaluada. load_settings no lee el .env: lo carga antes quien arranca (la API, los
scripts) con load_dotenv sin override, así que una variable definida en el shell gana sobre la del .env.

Ninguna variable de configuración tiene un valor por defecto en el código: si falta una, no se arranca. El error
lista juntas todas las variables que faltan o son inválidas.

La configuración la usa la versión actual del RAG (v3d_sanitize_luna, ver backend/rag/versions.py), la API
(rutas, base de tickets, /ready), la ingesta y los scripts de evaluación. Las versiones anteriores conservan la
configuración con la que se evaluaron, fija en su función de versions.py.
"""
import os
import re
from collections.abc import Iterable
from typing import Annotated

from pydantic import Field, PositiveInt, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# credenciales: vacías en .env.example; cada proceso exige las que usa (ver load_settings)
CREDENTIALS = ('OPENAI_API_KEY', 'API_KEYS')


class ConfigError(ValueError):
    """Configuración inválida: el mensaje lista cada variable que falta o es inválida."""


def parse_api_keys(value: str) -> dict[str, str]:
    """Lee API_KEYS ("clave1:cliente1,clave2:cliente2").

    Args:
        value: el valor de la variable.

    Returns:
        Dict clave -> nombre del cliente.

    Raises:
        ValueError: si no hay ninguna clave bien formada.
    """
    pairs = [p.split(':', 1) for p in value.split(',') if ':' in p]
    keys = {k.strip(): c.strip() for k, c in pairs if k.strip() and c.strip()}
    if not keys:
        raise ValueError('API_KEYS está vacía o mal formada. Formato: "clave1:cliente1,clave2:cliente2"')
    return keys


def model_spec(value: str) -> str:
    """Valida un modelo de chat 'proveedor:modelo' (el formato de create_chat en backend/llm/chat.py)."""
    from backend.llm.chat import PROVIDERS
    provider, sep, model = value.partition(':')
    if not sep or not model.strip() or provider not in PROVIDERS:
        raise ValueError(f'{value!r}: use "proveedor:modelo" con proveedor en {list(PROVIDERS)}')
    return value


def split_list(value):
    """Una lista separada por comas o espacios ('a b', 'a,b') -> tupla."""
    if isinstance(value, str):
        return tuple(v for v in re.split(r'[\s,]+', value) if v)
    return value


# lista separada por comas o espacios; NoDecode: no se lee como JSON
TextList = Annotated[tuple[str, ...], NoDecode, Field(min_length=1)]


class Settings(BaseSettings):
    """La configuración, una variable de entorno por campo (el nombre del campo en mayúsculas)."""
    model_config = SettingsConfigDict(extra='ignore')

    # credenciales (opcionales acá: load_settings exige las que se le pidan)
    openai_api_key: SecretStr | None = None
    api_keys: SecretStr | None = None

    # API y rutas
    rag_version: str = Field(min_length=1)
    chroma_dir: str = Field(min_length=1)
    tickets_db: str = Field(min_length=1)
    corpus_dir: str = Field(min_length=1)
    eval_dataset: str = Field(min_length=1)

    # embeddings e índice
    embedding_model: str
    embedding_dimension: PositiveInt
    chunker: str

    # modelos de chat de la versión actual y sus parámetros de generación
    generation_model: str
    rewrite_model: str
    router_model: str
    tools_model: str
    llm_temperature: float = Field(ge=0, le=2)
    llm_max_output_tokens: PositiveInt | None

    # RAG y agente
    top_k: PositiveInt
    min_score: float = Field(ge=0, le=1)
    rewrite_prompt: str
    max_tool_steps: PositiveInt
    sanitize_allowed_domains: TextList

    # generación de preguntas y evaluación
    question_generation_model: str
    question_seed: int
    judge_models: TextList
    eval_seed: int

    @field_validator('openai_api_key', 'api_keys', mode='before')
    @classmethod
    def empty_is_missing(cls, value):
        """Una credencial vacía (como en .env.example) es una que falta."""
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator('api_keys')
    @classmethod
    def api_keys_format(cls, value: SecretStr | None):
        """API_KEYS bien formada (sin mostrar su valor en el error)."""
        if value is not None:
            parse_api_keys(value.get_secret_value())
        return value

    @field_validator('generation_model', 'rewrite_model', 'router_model', 'question_generation_model')
    @classmethod
    def chat_spec(cls, value: str) -> str:
        return model_spec(value)

    @field_validator('tools_model')
    @classmethod
    def tools_spec(cls, value: str) -> str:
        """El loop de herramientas (call_tools) solo está implementado para OpenAI."""
        if not model_spec(value).startswith('openai:'):
            raise ValueError(f'{value!r}: el loop de herramientas solo está implementado para openai')
        return value

    @field_validator('embedding_model')
    @classmethod
    def embedding_spec(cls, value: str) -> str:
        """Los embeddings solo están implementados para OpenAI (backend/rag/embeddings.py)."""
        provider, sep, model = value.partition(':')
        if provider != 'openai' or not sep or not model.strip():
            raise ValueError(f'{value!r}: use "openai:modelo" (solo hay embeddings de openai)')
        return value

    @field_validator('chunker')
    @classmethod
    def known_chunker(cls, value: str) -> str:
        from backend.rag.chunking.versions import CHUNKERS
        if value not in CHUNKERS:
            raise ValueError(f'{value!r} no existe; versiones del chunking: {list(CHUNKERS)}')
        return value

    @field_validator('rewrite_prompt')
    @classmethod
    def known_prompt(cls, value: str) -> str:
        from backend.rag.v2_query_rewriting.rag import PROMPTS
        if value not in PROMPTS:
            raise ValueError(f'{value!r} no existe; prompts de reescritura: {list(PROMPTS)}')
        return value

    @field_validator('llm_max_output_tokens', mode='before')
    @classmethod
    def none_is_no_limit(cls, value):
        """'none' es sin tope: no se manda el parámetro y el máximo es el del modelo."""
        return None if isinstance(value, str) and value.strip().lower() == 'none' else value

    @field_validator('sanitize_allowed_domains', 'judge_models', mode='before')
    @classmethod
    def as_list(cls, value):
        return split_list(value)

    @field_validator('judge_models')
    @classmethod
    def judge_specs(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(model_spec(v) for v in value)

    @property
    def embedding_model_name(self) -> str:
        """El modelo de embeddings sin el proveedor ('text-embedding-3-small'), como lo guarda el índice."""
        return self.embedding_model.partition(':')[2]


def load_settings(require: Iterable[str] = ()) -> Settings:
    """Lee y valida la configuración de las variables de entorno.

    Args:
        require: credenciales que este proceso necesita (de CREDENTIALS): faltan si no están o están vacías.

    Returns:
        La configuración.

    Raises:
        ConfigError: con todas las variables que faltan o son inválidas (sin sus valores).
    """
    problems, settings = [], None
    try:
        settings = Settings()
    except ValidationError as e:
        for err in e.errors():
            name = str(err['loc'][0]).upper() if err['loc'] else '?'
            problems.append(f'{name}: falta' if err['type'] == 'missing' else f'{name}: {err["msg"]}')
    for name in require:
        if not os.environ.get(name, '').strip():
            problems.append(f'{name}: falta (credencial)')
    if problems:
        raise ConfigError('Configuración inválida (completá .env a partir de .env.example):\n  '
                          + '\n  '.join(problems))
    return settings
