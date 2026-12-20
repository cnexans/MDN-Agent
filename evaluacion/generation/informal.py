"""Variantes informales en español: la misma pregunta escrita como en un chat (xq, q, tb, x, sin tildes...).

Las redacta un LLM a partir de las preguntas base en español de todos los tipos. La respuesta esperada,
los chunks, el grupo y la partición son los de la pregunta original.
"""
import json
import logging

from pydantic import BaseModel

from backend.llm.chat import ChatModel

logger = logging.getLogger(__name__)

SYSTEM = (
    'You rewrite questions in Spanish the way people really type in a chat or a forum: informal, quick and '
    'with texting abbreviations. You keep exactly the same meaning and the same request.'
)

PROMPT = """Rewrite each question in informal chat Spanish.
- Use texting abbreviations where natural: porque/por qué -> xq, que -> q, también -> tb, por -> x, de -> d,
  para -> pa, mucho -> mxo, gracias -> grax, mensaje -> msj, nada -> nd, vos/tú forms, etc.
- Often drop opening ¿ ¡ and accents, use lowercase, and add filler like "che", "una consulta", "alguien sabe".
- Vary the style between questions: not every question needs every trick.
- Keep code, API names and identifiers (for example Array.prototype.map, async/await) unchanged.
- Do not answer the questions. Return exactly one rewrite per question, in the same order.

<questions>
{questions}
</questions>"""


class Rewrites(BaseModel):
    """Salida del LLM: una reescritura por pregunta, en el mismo orden."""
    rewrites: list[str]


def rewrite_batch(llm: ChatModel, questions: list[str]) -> list[str]:
    """Reescribe un lote de preguntas; si el LLM devuelve otra cantidad, las reescribe de a una.

    Args:
        llm: modelo que reescribe.
        questions: preguntas en español.

    Returns:
        Una reescritura por pregunta, en el mismo orden.
    """
    out = llm.generate(SYSTEM, PROMPT.format(questions=json.dumps(questions, ensure_ascii=False, indent=1)), Rewrites)
    if len(out.rewrites) == len(questions):
        return out.rewrites
    logger.warning('informal: el LLM devolvió %d de %d; se reescriben de a una', len(out.rewrites), len(questions))
    return [rewrite_batch(llm, [q])[0] if len(questions) > 1 else (out.rewrites or [q])[0] for q in questions]


def informal_variants(rows, llm: ChatModel, batch_size: int = 10):
    """Genera una variante informal de cada pregunta en español.

    Args:
        rows: preguntas con el formato del dataset; se usan las de idioma 'es'.
        llm: modelo que reescribe.
        batch_size: preguntas por llamada al LLM.

    Yields:
        Preguntas con id '<id original>-informal', más 'variacion_de' (id original) y 'variacion' ('informal').
    """
    spanish = [r for r in rows if r.get('idioma') == 'es']
    for i in range(0, len(spanish), batch_size):
        batch = spanish[i:i + batch_size]
        for row, text in zip(batch, rewrite_batch(llm, [r['pregunta'] for r in batch])):
            yield {
                **row,
                'id': f'{row["id"]}-informal',
                'pregunta': text.strip(),
                'variacion_de': row['id'],
                'variacion': 'informal',
            }
