"""Generación de preguntas single_chunk y multi_chunk con un LLM, a partir del CSV de chunks.

Cada pregunta se genera en varios idiomas (inglés, español y portugués), con la respuesta esperada
en el idioma de la pregunta, y tiene el formato de evaluacion/dataset.json:
{"id", "tipo", "particion", "idioma", "grupo", "pregunta", "respuesta_esperada", "chunk_ids", "documento", "slugs"}.
"slugs" son los slugs de MDN de los documentos de origen de los chunk_ids (por ejemplo Web/JavaScript/Guide/Closures).
Las versiones de una misma pregunta comparten "grupo" y partición.
"""
import hashlib
import json
import logging
import random

import pandas as pd
from pydantic import BaseModel, Field, create_model

from backend.llm.chat import ChatModel

logger = logging.getLogger(__name__)

# Código de idioma -> nombre que se le da al LLM.
LANGUAGES = {
    'en': 'English',
    'es': 'Spanish',
    'pt': 'Portuguese',
}

LANGUAGE_RULES = """
Write the question and its answer in each of these languages: {languages}.
- In each language, the question must read as a native-speaking developer would write it, not as a literal translation.
- Each answer is in the same language as its question.
- Keep code, API names and identifiers (for example Array.prototype.map, async/await) unchanged."""

SYSTEM = (
    'You write evaluation questions for a retrieval-augmented assistant over the MDN Web Docs. '
    'Questions must sound like a real web developer asking, and answers must be supported only '
    'by the text you are given.'
)

SINGLE_PROMPT = """Document: {title} ({slug})
Section: {heading}

<chunk>
{text}
</chunk>

Write ONE question that is fully answered by this chunk alone, and its expected answer.
Rules:
- The question must make sense without seeing the chunk: name the feature, API or concept.
- Do not copy phrases from the chunk: paraphrase with the words a developer would use.
- The answer is 1 to 3 sentences, supported only by the chunk.
- If the chunk has nothing to ask about (only links, a compatibility table, a stub), set answerable to false.""" + LANGUAGE_RULES

MULTI_PROMPT = """<chunk id="A">
Document: {title_a} ({slug_a})
Section: {heading_a}

{text_a}
</chunk>

<chunk id="B">
Document: {title_b} ({slug_b})
Section: {heading_b}

{text_b}
</chunk>

Write ONE question that can only be answered by combining information from BOTH chunks, and its expected answer.
Rules:
- The question must make sense without seeing the chunks: name the features, APIs or concepts.
- Do not copy phrases from the chunks: paraphrase with the words a developer would use.
- The answer is 1 to 4 sentences, supported only by the two chunks, and uses information from each.
- If no natural question needs both chunks, set answerable to false.""" + LANGUAGE_RULES


class QuestionAnswer(BaseModel):
    """Una pregunta y su respuesta esperada, en un idioma."""
    question: str
    answer: str


def multilingual_schema(languages) -> type[BaseModel]:
    """Salida del LLM: si se puede preguntar y, por cada idioma, la pregunta y su respuesta.

    Args:
        languages: códigos de LANGUAGES, por ejemplo ['en', 'es', 'pt'].

    Returns:
        Un modelo pydantic con 'answerable' y un campo QuestionAnswer por idioma.
    """
    fields = {lang: (QuestionAnswer, ...) for lang in languages}
    answerable = (bool, Field(description='false if no good question can be written from the given text'))
    return create_model('MultilingualQuestion', answerable=answerable, **fields)


def language_list(languages) -> str:
    """Los idiomas como texto para el prompt, por ejemplo 'English (en), Spanish (es)'."""
    return ', '.join(f'{LANGUAGES[lang]} ({lang})' for lang in languages)


def by_language(out, base_id: str, question_type: str, languages, calibration_share: float, **extra):
    """Arma una pregunta del dataset por idioma a partir de la salida del LLM.

    Args:
        out: salida del LLM (ver multilingual_schema).
        base_id: id compartido por las versiones; cada una agrega '-<idioma>'.
        question_type: tipo de la pregunta.
        languages: códigos de idioma.
        calibration_share: fracción de preguntas para calibración.
        **extra: campos que van iguales en todas las versiones (chunk_ids, documento, ...).

    Returns:
        Lista de preguntas, todas con el mismo grupo y la misma partición.
    """
    split = partition(base_id, calibration_share)
    return [{
        'id': f'{base_id}-{lang}',
        'tipo': question_type,
        'particion': split,
        'idioma': lang,
        'grupo': base_id,
        'pregunta': getattr(out, lang).question,
        'respuesta_esperada': getattr(out, lang).answer,
        **extra,
    } for lang in languages]


def eligible(chunks: pd.DataFrame, min_tokens: int = 50, max_tokens: int = 2000) -> pd.DataFrame:
    """Chunks aptos para generar preguntas: con texto y de un tamaño razonable.

    Args:
        chunks: DataFrame del CSV de chunks.
        min_tokens: mínimo de tokens; los más cortos suelen dar preguntas triviales.
        max_tokens: máximo de tokens, para acotar el prompt.

    Returns:
        Las filas aptas.
    """
    has_text = chunks['text'].str.strip() != ''
    in_range = chunks['n_tokens'].between(min_tokens, max_tokens)
    return chunks[has_text & in_range]


def partition(qid: str, calibration_share: float) -> str:
    """Asigna la partición de forma determinística a partir del id.

    Args:
        qid: id de la pregunta.
        calibration_share: fracción de preguntas que van a calibración (0 a 1).

    Returns:
        'calibracion' o 'prueba'.
    """
    bucket = int(hashlib.sha256(qid.encode('utf-8')).hexdigest(), 16) % 1000 / 1000
    return 'calibracion' if bucket < calibration_share else 'prueba'


def generate_single(chunks: pd.DataFrame, llm: ChatModel, n: int, seed: int = 42,
                    calibration_share: float = 0.3, languages=tuple(LANGUAGES)):
    """Genera preguntas que se responden con un solo chunk, en cada idioma.

    Recorre los chunks aptos en un orden aleatorio fijado por seed hasta aceptar n preguntas.
    Las que el LLM marca como no respondibles se descartan. Una llamada al LLM por chunk
    devuelve todas las versiones.

    Args:
        chunks: DataFrame del CSV de chunks.
        llm: modelo que redacta pregunta y respuesta.
        n: cantidad de preguntas a generar, sin contar idiomas (salen n × len(languages) filas).
        seed: semilla del orden de los chunks.
        calibration_share: fracción de preguntas para calibración.
        languages: códigos de LANGUAGES.

    Yields:
        Preguntas con el formato del dataset, una por idioma.
    """
    schema = multilingual_schema(languages)
    pool = eligible(chunks).sample(frac=1, random_state=seed)
    accepted = discarded = 0
    for row in pool.itertuples():
        if accepted >= n:
            break
        prompt = SINGLE_PROMPT.format(title=row.title, slug=row.slug, heading=row.heading or '(intro)', text=row.text,
                                      languages=language_list(languages))
        out = llm.generate(SYSTEM, prompt, schema)
        if not out.answerable:
            discarded += 1
            continue
        accepted += 1
        yield from by_language(out, f'sc-{row.id}', 'single_chunk', languages, calibration_share,
                               chunk_ids=[row.id], documento=row.doc_id, slugs=[row.slug])
    logger.info('single_chunk: %d aceptadas, %d descartadas por el LLM', accepted, discarded)


def candidate_pairs(chunks: pd.DataFrame, seed: int = 42):
    """Pares de chunks relacionados: del mismo documento o de documentos enlazados.

    Args:
        chunks: DataFrame del CSV de chunks (ya filtrado con eligible).
        seed: semilla del orden y de la elección del par.

    Yields:
        Tuplas (fila A, fila B, relación), con relación 'mismo_documento' o 'enlazado'. No repite pares.
    """
    rng = random.Random(seed)
    rows = list(chunks.itertuples())
    by_doc = {}
    for row in rows:
        by_doc.setdefault(row.doc_id, []).append(row)
    rng.shuffle(rows)

    seen = set()
    for a in rows:
        options = [(b, 'mismo_documento') for b in by_doc[a.doc_id] if b.id != a.id]
        options += [(b, 'enlazado') for doc in json.loads(a.edges) if doc != a.doc_id for b in by_doc.get(doc, [])]
        options = [(b, rel) for b, rel in options if frozenset((a.id, b.id)) not in seen]
        if not options:
            continue
        b, relation = rng.choice(options)
        seen.add(frozenset((a.id, b.id)))
        yield a, b, relation


def generate_multi(chunks: pd.DataFrame, llm: ChatModel, n: int, seed: int = 42,
                   calibration_share: float = 0.3, languages=tuple(LANGUAGES)):
    """Genera preguntas que necesitan combinar dos chunks relacionados (ver candidate_pairs), en cada idioma.

    Args:
        chunks: DataFrame del CSV de chunks.
        llm: modelo que redacta pregunta y respuesta.
        n: cantidad de preguntas a generar, sin contar idiomas (salen n × len(languages) filas).
        seed: semilla de la elección de pares.
        calibration_share: fracción de preguntas para calibración.
        languages: códigos de LANGUAGES.

    Yields:
        Preguntas con el formato del dataset, una por idioma, más 'relacion' (cómo se eligió el par).
    """
    schema = multilingual_schema(languages)
    accepted = discarded = 0
    for a, b, relation in candidate_pairs(eligible(chunks), seed):
        if accepted >= n:
            break
        prompt = MULTI_PROMPT.format(
            title_a=a.title, slug_a=a.slug, heading_a=a.heading or '(intro)', text_a=a.text,
            title_b=b.title, slug_b=b.slug, heading_b=b.heading or '(intro)', text_b=b.text,
            languages=language_list(languages),
        )
        out = llm.generate(SYSTEM, prompt, schema)
        if not out.answerable:
            discarded += 1
            continue
        accepted += 1
        yield from by_language(out, f'mc-{a.id}+{b.id}', 'multi_chunk', languages, calibration_share,
                               chunk_ids=[a.id, b.id], documento=a.doc_id,
                               slugs=list(dict.fromkeys([a.slug, b.slug])), relacion=relation)
    logger.info('multi_chunk: %d aceptadas, %d descartadas por el LLM', accepted, discarded)
