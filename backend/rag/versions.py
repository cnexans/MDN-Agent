"""Versiones del RAG: nombre -> función que arma esa versión.

Cada versión se llama v<N>_<técnica> (v0_naive, v1_rerank, ...) y su código vive en backend/rag/v<N>_<técnica>/.
Las variantes de una misma técnica (por ejemplo, distintos prompts) se distinguen con una letra: v2a_..., v2b_...
Cada una usa una versión del chunking (backend/rag/chunking/versions.py), que define su colección de Chroma.
La API la expone en /<vN>/predict (ver prefix), y evaluar.py, topk_sweep.py, threshold_sweep.py y plots.py
la eligen con --system <nombre>.

Cada versión define su propia configuración (k, umbral de relevancia, modelos...), elegida con los barridos.
La versión actual (DEFAULT_VERSION) la toma de las variables de entorno (backend/config.py, valores en
.env.example, los mismos con que se evaluó); las anteriores la tienen fija en su función.
La API y la evaluación la arman con la misma función, así que la API sirve exactamente lo que se evaluó.
Los barridos pueden pisar k y min_score para explorar otros valores.

La función de cada versión recibe (chroma_dir='data/chroma', collection=None, k=None, min_score=None);
k y min_score en None significan "los de la versión". La versión armada expone:
    retrieve(question) -> list[Chunk]                             su estrategia de recuperación completa
    retrieve_many(questions) -> list[list[Chunk]]                 lo mismo, en lote (evaluación)
    answer(question, chunks=None, history=None) -> Answer         respuesta con citas
    describe() -> dict                                            configuración y tokens consumidos
    k, min_score                                                  configuración de recuperación

Para sumar una versión nueva, se agrega su función a VERSIONS; la API, evaluar.py y los barridos la usan sin
cambios.
"""
import os

from backend.agent.graph import AgentRAG
from backend.config import Settings, load_settings
from backend.llm.chat import ChatModel, OpenAIChat, create_chat
from backend.rag.embeddings import OpenAIEmbeddings
from backend.rag.ingestion.ingestor import default_collection_name
from backend.rag.retrieval import DenseRetriever
from backend.rag.v0_naive import NaiveRAG
from backend.rag.v2_query_rewriting import QueryRewritingRAG

EMBEDDING_MODEL = 'text-embedding-3-small'


def naive(name: str, generation_model: str, k: int, min_score: float | None, chroma_dir: str,
          collection: str | None) -> NaiveRAG:
    """Naive RAG sobre el chunking v0_headings: búsqueda densa en Chroma, top-k chunks (opcionalmente filtrados
    por umbral de relevancia) en el prompt y el modelo de OpenAI dado con temperatura 0."""
    api_key = os.environ.get('OPENAI_API_KEY')
    collection = collection or default_collection_name(EMBEDDING_MODEL, 'v0_headings')
    retriever = DenseRetriever(OpenAIEmbeddings(EMBEDDING_MODEL, api_key), chroma_dir, collection, k)
    rag = NaiveRAG(retriever, OpenAIChat(generation_model, api_key, temperature=0), k, min_score)
    rag.name, rag.chunker = name, 'v0_headings'
    return rag


def build_v0_naive(chroma_dir: str = 'data/chroma', collection: str | None = None, k: int | None = None,
                   min_score: float | None = None) -> NaiveRAG:
    """v0: naive RAG con gpt-4.1-mini. k=15 según su barrido de top-k (20261220-132043_sweep_v0_naive_2judges);
    sin umbral."""
    return naive('v0_naive', 'gpt-4.1-mini', k or 15, min_score, chroma_dir, collection)


def build_v1_naive_luna(chroma_dir: str = 'data/chroma', collection: str | None = None, k: int | None = None,
                        min_score: float | None = None) -> NaiveRAG:
    """v1: el mismo naive RAG con gpt-6-luna, más nuevo y 3 a 4 veces más barato por token que gpt-4.1-mini.
    k=20 según su barrido de top-k (20261222-202217_sweep_v1_naive_luna) y umbral 0.3 según su barrido de
    umbral (20261222-202916_threshold_v1_naive_luna)."""
    return naive('v1_naive_luna', 'gpt-6-luna', k or 20, 0.3 if min_score is None else min_score,
                 chroma_dir, collection)


def chat(settings: Settings, spec: str) -> ChatModel:
    """Un modelo de chat de la configuración, con su temperatura y su tope de tokens de salida."""
    return create_chat(spec, temperature=settings.llm_temperature, max_tokens=settings.llm_max_output_tokens)


def query_rewriting(name: str, prompt: str, chroma_dir: str, collection: str | None, k: int | None,
                    min_score: float | None, settings: Settings | None = None) -> QueryRewritingRAG:
    """v1 (gpt-6-luna, k=20, umbral 0.3) con reescritura de la query por gpt-6-luna con el prompt dado (ver
    backend/rag/v2_query_rewriting). k y umbral son los de v1: no se barrieron de nuevo.

    Con settings (la versión actual), el modelo de embeddings, el chunking, los modelos, k y el umbral salen de
    la configuración en vez de los fijos de arriba."""
    api_key = os.environ.get('OPENAI_API_KEY')
    if settings is None:
        embedding_model, chunker, default_k, default_min_score = EMBEDDING_MODEL, 'v0_headings', 20, 0.3
        llm, rewriter = OpenAIChat('gpt-6-luna', api_key, temperature=0), OpenAIChat('gpt-6-luna', api_key, temperature=0)
    else:
        embedding_model, chunker = settings.embedding_model_name, settings.chunker
        default_k, default_min_score = settings.top_k, settings.min_score
        llm, rewriter = chat(settings, settings.generation_model), chat(settings, settings.rewrite_model)
    collection = collection or default_collection_name(embedding_model, chunker)
    k = k or default_k
    retriever = DenseRetriever(OpenAIEmbeddings(embedding_model, api_key), chroma_dir, collection, k)
    rag = QueryRewritingRAG(retriever, llm, rewriter, prompt, k,
                            default_min_score if min_score is None else min_score)
    rag.name, rag.chunker = name, chunker
    return rag


def build_v2a_rewrite_luna(chroma_dir: str = 'data/chroma', collection: str | None = None, k: int | None = None,
                           min_score: float | None = None) -> QueryRewritingRAG:
    """v2a: se busca con una query en inglés con los términos de la guía. Es la mejor de las tres variantes en el
    modo fracción (corridas 20261222-2332*_f0.25) y la versión por defecto."""
    return query_rewriting('v2a_rewrite_luna', 'rewrite', chroma_dir, collection, k, min_score)


def build_v2b_hyde_luna(chroma_dir: str = 'data/chroma', collection: str | None = None, k: int | None = None,
                        min_score: float | None = None) -> QueryRewritingRAG:
    """v2b: HyDE, se busca con un pasaje hipotético de la guía que respondería la pregunta."""
    return query_rewriting('v2b_hyde_luna', 'hyde', chroma_dir, collection, k, min_score)


def build_v2c_multi_query_luna(chroma_dir: str = 'data/chroma', collection: str | None = None, k: int | None = None,
                               min_score: float | None = None) -> QueryRewritingRAG:
    """v2c: se busca con tres queries en inglés y con la pregunta original."""
    return query_rewriting('v2c_multi_query_luna', 'multi_query', chroma_dir, collection, k, min_score)


def build_v2d_rewrite_intent_luna(chroma_dir: str = 'data/chroma', collection: str | None = None,
                                  k: int | None = None, min_score: float | None = None) -> QueryRewritingRAG:
    """v2d: como v2a, con un prompt que no cambia la intención ni el lenguaje o tecnología que nombra el mensaje
    (en v2a, preguntas sobre Java o Ruby se reescribían como preguntas de JavaScript)."""
    return query_rewriting('v2d_rewrite_intent_luna', 'rewrite_intent', chroma_dir, collection, k, min_score)


def agent_luna(name: str, chroma_dir: str, collection: str | None, k: int | None, min_score: float | None,
               clean_input: bool = False, clean_output: bool = False, settings: Settings | None = None) -> AgentRAG:
    """El agente de v3 sobre v2a, con gpt-6-luna en el router y en el loop de herramientas.

    Con settings (la versión actual), el prompt de reescritura, los modelos, el máximo de pasos de herramientas y
    los dominios permitidos salen de la configuración (ver query_rewriting)."""
    if settings is None:
        rag = query_rewriting('v2a_rewrite_luna', 'rewrite', chroma_dir, collection, k, min_score)
        api_key = os.environ.get('OPENAI_API_KEY')
        agent = AgentRAG(rag, OpenAIChat('gpt-6-luna', api_key, temperature=0), OpenAIChat('gpt-6-luna', api_key, temperature=0),
                         clean_input=clean_input, clean_output=clean_output)
    else:
        rag = query_rewriting('v2a_rewrite_luna', settings.rewrite_prompt, chroma_dir, collection, k, min_score,
                              settings)
        agent = AgentRAG(rag, chat(settings, settings.router_model), chat(settings, settings.tools_model),
                         settings.max_tool_steps, clean_input=clean_input, clean_output=clean_output,
                         allowed_domains=settings.sanitize_allowed_domains)
    agent.name, agent.chunker = name, rag.chunker
    return agent


def build_v3_agent_luna(chroma_dir: str = 'data/chroma', collection: str | None = None, k: int | None = None,
                        min_score: float | None = None) -> AgentRAG:
    """v3: agente de LangGraph (backend/agent/graph.py) sobre v2a: clasifica el mensaje, responde con el RAG o
    abre un ticket si la evidencia no alcanza, rechaza lo fuera de dominio y atiende los pedidos sobre tickets.
    El router y el loop de herramientas usan gpt-6-luna. Sin saneamiento de la entrada ni de la salida."""
    return agent_luna('v3_agent_luna', chroma_dir, collection, k, min_score)


def build_v3b_sanitize_input_luna(chroma_dir: str = 'data/chroma', collection: str | None = None, k: int | None = None,
                                  min_score: float | None = None) -> AgentRAG:
    """v3 saneando la entrada (backend/agent/sanitize.py): sin URLs, imágenes, links ni comentarios HTML del
    usuario fuera del código."""
    return agent_luna('v3b_sanitize_input_luna', chroma_dir, collection, k, min_score, clean_input=True)


def build_v3c_sanitize_output_luna(chroma_dir: str = 'data/chroma', collection: str | None = None, k: int | None = None,
                                   min_score: float | None = None) -> AgentRAG:
    """v3 saneando la salida: links e imágenes solo de developer.mozilla.org."""
    return agent_luna('v3c_sanitize_output_luna', chroma_dir, collection, k, min_score, clean_output=True)


def build_v3d_sanitize_luna(chroma_dir: str = 'data/chroma', collection: str | None = None, k: int | None = None,
                            min_score: float | None = None) -> AgentRAG:
    """v3 saneando la entrada y la salida. Es la versión actual: su configuración sale de las variables de entorno
    (backend/config.py), con los valores de .env.example, los mismos con que se evaluó (k=20, umbral 0.3, gpt-6-luna...).

    Raises:
        ConfigError: si falta o es inválida alguna variable."""
    return agent_luna('v3d_sanitize_luna', chroma_dir, collection, k, min_score, clean_input=True, clean_output=True,
                      settings=load_settings())


VERSIONS = {
    'v0_naive': build_v0_naive,
    'v1_naive_luna': build_v1_naive_luna,
    'v2a_rewrite_luna': build_v2a_rewrite_luna,
    'v2b_hyde_luna': build_v2b_hyde_luna,
    'v2c_multi_query_luna': build_v2c_multi_query_luna,
    'v2d_rewrite_intent_luna': build_v2d_rewrite_intent_luna,
    'v3_agent_luna': build_v3_agent_luna,
    'v3b_sanitize_input_luna': build_v3b_sanitize_input_luna,
    'v3c_sanitize_output_luna': build_v3c_sanitize_output_luna,
    'v3d_sanitize_luna': build_v3d_sanitize_luna,
}

DEFAULT_VERSION = 'v3d_sanitize_luna'


def prefix(version: str) -> str:
    """Prefijo de rutas de una versión: 'v0_naive' -> 'v0', 'v2a_rewrite_luna' -> 'v2a'."""
    return version.split('_', 1)[0]
