"""Preguntas generadas viendo solo el título del documento, para no heredar el vocabulario del chunk.

Dos pasos por documento:
1. El LLM ve solo el título y escribe una pregunta que haría un desarrollador, en cada idioma.
2. Otra llamada recibe la pregunta y todos los chunks del documento numerados, marca el conjunto mínimo
   de chunks que la responden y redacta la respuesta esperada a partir de ellos. Si ninguno la
   responde, o si hacen falta más de max_chunks chunks (pregunta demasiado amplia), se descarta.

El tipo sale de cuántos chunks se marcaron: uno es single_chunk, varios es multi_chunk. Las preguntas
llevan 'origen': 'titulo' para separarlas de las generadas viendo el chunk. Solo se consideran los
chunks del mismo documento: si la respuesta también está en otro documento, no queda etiquetada.
"""
import logging
from types import SimpleNamespace

import pandas as pd
from pydantic import BaseModel, Field, create_model

from backend.llm.chat import ChatModel
from evaluacion.generation.questions import LANGUAGES, QuestionAnswer, by_language, language_list

logger = logging.getLogger(__name__)

SYSTEM = (
    'You write evaluation questions for a retrieval-augmented assistant over the MDN JavaScript Guide. '
    'Questions must sound like a real web developer asking.'
)

QUESTION_PROMPT = """Document title: {title}

Write ONE question that a web developer could ask and that a page with this title would likely answer.
- You only see the title: ask about the topic, do not assume details of the page.
- Ask about ONE concrete thing that can be answered in a few sentences, not an overview of the whole topic
  (for example "how do I wait for several promises at once?", not "how do promises work?").
- Ask it the way a developer would, in their own words, not as a quiz.
- Write the question in each of these languages: {languages}. In each language it must read as a native
  speaker would write it, not as a literal translation. Keep code and API names unchanged."""

LABEL_PROMPT = """Question: {question}

Chunks of the MDN page "{title}":

{chunks}

Which chunks contain the information needed to answer the question?
- Return the smallest set of chunk numbers that together answer it fully.
- Then write the expected answer (1 to 4 sentences), supported only by those chunks, in each of these
  languages: {languages}. Each answer in its own language. Keep code and API names unchanged.
- If the chunks do not answer the question, set answerable to false."""


def question_schema(languages) -> type[BaseModel]:
    """Salida del paso 1: la pregunta en cada idioma."""
    return create_model('TitleQuestion', **{lang: (str, ...) for lang in languages})


def label_schema(languages) -> type[BaseModel]:
    """Salida del paso 2: si se responde, qué chunks la responden y la respuesta en cada idioma."""
    return create_model(
        'TitleLabels',
        answerable=(bool, Field(description='false if the chunks do not answer the question')),
        chunks=(list[int], Field(description='numbers of the chunks needed to answer')),
        **{lang: (str, ...) for lang in languages},
    )


def format_chunks(chunks: pd.DataFrame) -> str:
    """Numera los chunks de un documento para el prompt de etiquetado."""
    return '\n\n'.join(f'<chunk n="{i}">\n{text.strip()}\n</chunk>' for i, text in enumerate(chunks['text'], start=1))


def document_order(chunks: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Documentos con texto, uno por fila, en el orden aleatorio (fijado por seed) en que se usan."""
    with_text = chunks[chunks['text'].str.strip() != '']
    return with_text.drop_duplicates('doc_id').sample(frac=1, random_state=seed)


def generate_from_titles(chunks: pd.DataFrame, llm: ChatModel, n: int, seed: int = 42,
                         calibration_share: float = 0.3, languages=tuple(LANGUAGES), max_chunks: int = 4):
    """Genera n preguntas (una por documento) viendo solo el título, y las etiqueta con los chunks.

    Args:
        chunks: DataFrame del CSV de chunks.
        llm: modelo que escribe y etiqueta.
        n: cantidad de preguntas a aceptar, sin contar idiomas (salen n × len(languages) filas).
        seed: semilla del orden de los documentos.
        calibration_share: fracción de preguntas para calibración.
        languages: códigos de LANGUAGES.
        max_chunks: se descartan las preguntas que necesitan más chunks que esto.

    Yields:
        Preguntas con el formato del dataset, una por idioma, más 'origen' ('titulo').
    """
    q_schema, l_schema = question_schema(languages), label_schema(languages)
    with_text = chunks[chunks['text'].str.strip() != '']
    accepted = discarded = 0
    for doc in document_order(chunks, seed).itertuples():
        if accepted >= n:
            break
        question = llm.generate(SYSTEM, QUESTION_PROMPT.format(title=doc.title, languages=language_list(languages)),
                                q_schema)
        doc_chunks = with_text[with_text['doc_id'] == doc.doc_id].sort_values('chunk_id')
        prompt = LABEL_PROMPT.format(question=getattr(question, languages[0]), title=doc.title,
                                     chunks=format_chunks(doc_chunks), languages=language_list(languages))
        labels = llm.generate(SYSTEM, prompt, l_schema)
        numbers = sorted({i for i in labels.chunks if 1 <= i <= len(doc_chunks)})
        if not labels.answerable or not numbers or len(numbers) > max_chunks:
            discarded += 1
            continue
        accepted += 1
        selected = doc_chunks.iloc[[i - 1 for i in numbers]]
        versions = {lang: QuestionAnswer(question=getattr(question, lang), answer=getattr(labels, lang))
                    for lang in languages}
        yield from by_language(
            SimpleNamespace(**versions), f'tq-{doc.doc_id}',
            'single_chunk' if len(numbers) == 1 else 'multi_chunk', languages, calibration_share,
            chunk_ids=selected['id'].tolist(), documento=doc.doc_id, slugs=[doc.slug], origen='titulo',
        )
    logger.info('titulo: %d aceptadas, %d descartadas (sin respuesta en los chunks o más de %d chunks)',
                accepted, discarded, max_chunks)
