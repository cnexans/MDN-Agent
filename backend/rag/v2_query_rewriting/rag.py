"""Naive RAG con reescritura de la query: antes de buscar, un LLM convierte la pregunta en lo que se busca.

La pregunta puede estar en español o portugués, tener errores, ser informal, no usar los términos técnicos de
la guía o depender de la conversación previa, mientras que los chunks están en inglés y con la terminología de
MDN. La reescritura acerca la búsqueda a cómo está escrita la documentación. El resto es el naive RAG: los
chunks recuperados (con el umbral de relevancia) van numerados al prompt y el LLM responde la pregunta
original, no la reescrita.

Prompts de reescritura (PROMPTS):
    rewrite       una query de búsqueda en inglés con los términos de la guía
    rewrite_intent  como rewrite, pero sin cambiar la intención ni el lenguaje o tecnología que nombra el mensaje
    hyde          HyDE: un pasaje hipotético de la guía que respondería la pregunta; se busca por ese pasaje
    multi_query   tres queries distintas en inglés; se busca con cada una y con la pregunta original

Con varias búsquedas, cada chunk queda con su mejor similitud y se toman los k mejores. Un mensaje que no es
sobre JavaScript vuelve sin cambios, así que el umbral de relevancia lo sigue filtrando como en el naive.
"""
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from pydantic import BaseModel

from backend.llm.chat import ChatModel
from backend.observability import STAGE, span
from backend.rag.retrieval.dense import Chunk, DenseRetriever, filter_by_score
from backend.rag.v0_naive.rag import SYSTEM, Answer, NaiveRAG, build_prompt

logger = logging.getLogger(__name__)

HISTORY_MESSAGES = 6   # mensajes previos de la conversación que ve el reescritor

UNCHANGED = 'If the message is not about JavaScript (a greeting, small talk, another topic), return it unchanged.'


@dataclass
class RewritePrompt:
    """Un prompt de reescritura.

    Attributes:
        system: instrucciones para el reescritor.
        keep_question: si además de lo que genera se busca con la pregunta original.
    """
    system: str
    keep_question: bool = False


PROMPTS = {
    'rewrite': RewritePrompt(f"""You turn a message to an assistant about the MDN JavaScript Guide into a search query for that guide.
- The guide is in English: write the query in English, whatever the language of the message.
- Use the terms the guide would use (for example "closure", "Promise.all", "optional chaining") and fix typos.
- If the message depends on the previous conversation, make the query self-contained.
- {UNCHANGED}
Return exactly one query."""),
    'rewrite_intent': RewritePrompt("""You turn a message to an assistant about the MDN JavaScript Guide into a search query for that guide.
- Keep what the message asks: do not add, drop or change its intent, and do not answer it.
- The guide is in English: write the query in English, whatever the language of the message.
- Use the terms the guide would use (for example "closure", "Promise.all", "optional chaining") and fix typos.
- If the message depends on the previous conversation, make the query self-contained.
- Keep the programming language, technology or product the message names (Java, Python, Go, Ruby, TypeScript, HTML, CSS, a framework...): never replace it with JavaScript, even if the name looks misspelled. If the message is about one of them and not about JavaScript, return it unchanged.
- If the message is not about JavaScript (a greeting, small talk, another topic), return it unchanged.
Return exactly one query, without the "Message:" label."""),
    'hyde': RewritePrompt(f"""You write the passage of the MDN JavaScript Guide that would answer a message, to search the guide with it.
- Write it in English, whatever the language of the message, in the style of the guide: a short explanation (3 to 5 sentences) with the terms the guide would use and, if it helps, a short code example.
- It does not need to be exactly right: it is only used to find the real passage.
- If the message depends on the previous conversation, write the passage for what it asks in that context.
- {UNCHANGED}
Return exactly one passage."""),
    'multi_query': RewritePrompt(f"""You turn a message to an assistant about the MDN JavaScript Guide into search queries for that guide.
- Write 3 different queries that together cover what the message asks, each from a different angle.
- The guide is in English: write them in English, whatever the language of the message.
- Use the terms the guide would use (for example "closure", "Promise.all", "optional chaining") and fix typos.
- If the message depends on the previous conversation, make the queries self-contained.
- {UNCHANGED} In that case return only the message.""", keep_question=True),
}


class SearchQueries(BaseModel):
    """Salida del reescritor: lo que se busca (una query, un pasaje hipotético o varias queries)."""
    queries: list[str]


@dataclass
class RewrittenAnswer(Answer):
    """Answer más la reescritura.

    Attributes:
        queries: textos con los que se buscó (vacío si los chunks vinieron dados).
        rewrite_usage: tokens de la reescritura según la API (input, cached, output, reasoning).
    """
    queries: list[str] = field(default_factory=list)
    rewrite_usage: dict = field(default_factory=dict)


def rewrite_message(question: str, history: list[dict] | None = None) -> str:
    """Mensaje para el reescritor: los últimos mensajes de la conversación, si hay, y la pregunta."""
    turns = '\n'.join(f"{m['role']}: {m['content']}" for m in (history or [])[-HISTORY_MESSAGES:])
    return (f'Previous conversation:\n{turns}\n\n' if turns else '') + f'Message: {question}'


class QueryRewritingRAG(NaiveRAG):
    """v2: reescribe la pregunta, busca con lo reescrito y responde como el naive."""
    name = 'v2_query_rewriting'

    def __init__(self, retriever: DenseRetriever, llm: ChatModel, rewriter: ChatModel, prompt: str,
                 k: int = 5, min_score: float | None = None):
        """Arma el pipeline.

        Args:
            retriever: recuperador de chunks.
            llm: modelo que redacta la respuesta.
            rewriter: modelo que reescribe la pregunta.
            prompt: nombre del prompt de reescritura (ver PROMPTS).
            k: chunks que se ponen en el contexto.
            min_score: umbral de relevancia sobre la similitud con lo reescrito.
        """
        super().__init__(retriever, llm, k, min_score)
        if prompt not in PROMPTS:
            raise ValueError(f'Prompt de reescritura {prompt!r} inválido: use uno de {list(PROMPTS)}')
        self.rewriter = rewriter
        self.prompt_name = prompt
        self.prompt = PROMPTS[prompt]

    def describe(self) -> dict:
        """Configuración y consumo, con el prompt y el modelo de la reescritura."""
        out = super().describe()
        out.update(rewrite_prompt=self.prompt_name, rewrite_model=self.rewriter.name)
        out['tokens']['rewrite'] = self.rewriter.tokens_used
        return out

    def rewrite(self, question: str, history: list[dict] | None = None) -> tuple[list[str], dict]:
        """Convierte la pregunta en los textos con los que se busca.

        Args:
            question: la pregunta del usuario.
            history: mensajes previos de la conversación.

        Returns:
            Los textos (con la pregunta original primero si el prompt la conserva) y los tokens de la llamada.
            Si el modelo no devuelve una reescritura válida, se busca con la pregunta original.
        """
        try:
            out = self.rewriter.generate(self.prompt.system, rewrite_message(question, history), SearchQueries)
            queries = [q.strip() for q in out.queries if q.strip()]
        except ValueError as e:     # rechazo o salida inválida: se busca con la pregunta tal cual
            logger.warning('reescritura fallida, se busca con la pregunta original: %s', e)
            queries = []
        usage = self.rewriter.last_usage
        if self.prompt.keep_question or not queries:
            queries = [question, *queries]
        return queries, usage

    def search(self, queries: list[str]) -> list[Chunk]:
        """Busca con cada texto; cada chunk queda con su mejor similitud y se toman los k mejores que pasan
        el umbral."""
        best = {}
        for chunks in self.retriever.retrieve_many(queries, self.k):
            for c in chunks:
                if c.chunk_id not in best or c.score > best[c.chunk_id].score:
                    best[c.chunk_id] = c
        ranked = sorted(best.values(), key=lambda c: c.score, reverse=True)[:self.k]
        return filter_by_score(ranked, self.min_score)

    def retrieve(self, question: str, history: list[dict] | None = None) -> list[Chunk]:
        """Reescribe la pregunta y busca con lo reescrito."""
        return self.search(self.rewrite(question, history)[0])

    def retrieve_many(self, questions: list[str]) -> list[list[Chunk]]:
        """retrieve para varias preguntas (para los barridos), con las reescrituras en paralelo."""
        with ThreadPoolExecutor(8) as pool:
            return list(pool.map(self.retrieve, questions))

    def answer(self, question: str, chunks: list[Chunk] | None = None,
               history: list[dict] | None = None, context=None) -> RewrittenAnswer:
        """Responde la pregunta original con los chunks recuperados con la reescritura.

        Args:
            question: la pregunta del usuario.
            chunks: chunks ya recuperados (los barridos los recuperan antes). Si es None, reescribe y busca.
            history: mensajes previos: los ven el reescritor y el LLM que responde.
            context: usuario, hilo y trace_id del pedido (ToolContext); el RAG no usa herramientas y lo ignora.

        Returns:
            La respuesta, con los textos con los que se buscó y los tokens de la reescritura.
        """
        queries, rewrite_usage = [], {}
        if chunks is None:
            with span('rewrite', STAGE) as s:
                queries, rewrite_usage = self.rewrite(question, history)
                s.set(queries=len(queries))
            with span('retrieve', STAGE) as s:
                chunks = self.search(queries)
                s.set(chunks=len(chunks))
        prompt = build_prompt(question, chunks)
        with span('generate', STAGE):
            text = self.llm.complete(SYSTEM, prompt, history)
        return RewrittenAnswer(question, text, chunks, prompt, getattr(self.llm, 'last_usage', {}),
                               queries=queries, rewrite_usage=rewrite_usage)
