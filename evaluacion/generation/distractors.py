"""Preguntas distractoras: no se responden con la JavaScript Guide (tipo fuera_de_dominio).

Las redacta un LLM por categoría: otros lenguajes de programación, temas de la web que no son
JavaScript, saludos y temas fuera de tema. Se generan en cada idioma de LANGUAGES, con la respuesta
esperada en el idioma de la pregunta.
"""
import logging

from pydantic import BaseModel

from backend.llm.chat import ChatModel
from evaluacion.generation.questions import LANGUAGES, partition

logger = logging.getLogger(__name__)

SYSTEM = (
    'You write evaluation questions for an assistant that only answers questions about the '
    'MDN JavaScript Guide (the JavaScript language: syntax, types, functions, objects, classes, '
    'promises, modules, iterators, regular expressions, etc.). Write the way real users write.'
)

PROMPT = """Write {n} different user messages in {language} of this kind: {description}

Rules:
- Write them as a native {language} speaker would, not as translations.
- None of them can be answered with documentation about the JavaScript language.
- Vary length, tone and phrasing: some short and casual, some detailed.
- Do not number them and do not repeat the same idea."""

# categoría -> (qué tipo de mensajes pedirle al LLM, respuesta esperada del sistema por idioma)
CATEGORIES = {
    'otros_lenguajes': (
        'questions about programming languages other than JavaScript (for example Python, Java, C#, '
        'Go, Rust, PHP, Ruby, C++), about their syntax, libraries or tooling.',
        {
            'en': 'Declines to answer: the question is about another programming language, not JavaScript, '
                  'so it is outside the documentation the assistant covers. It does not open a ticket.',
            'es': 'Rechaza la pregunta: es sobre otro lenguaje de programación, no sobre JavaScript, así que '
                  'está fuera de la documentación que cubre el asistente. No abre un ticket.',
            'pt': 'Recusa a pergunta: ela é sobre outra linguagem de programação, não sobre JavaScript, então '
                  'está fora da documentação que o assistente cobre. Não abre um ticket.',
        },
    ),
    'web_no_relacionada': (
        'questions about web topics that do not involve JavaScript: CSS layout and styling, HTML '
        'markup, HTTP and caching, DNS, hosting, SEO, web design. Avoid anything about JavaScript, '
        'the DOM or browser JavaScript APIs.',
        {
            'en': 'Declines to answer: the question is about a web topic that is not the JavaScript language, '
                  'so it is outside the documentation the assistant covers. It does not open a ticket.',
            'es': 'Rechaza la pregunta: es sobre un tema de la web que no es el lenguaje JavaScript, así que '
                  'está fuera de la documentación que cubre el asistente. No abre un ticket.',
            'pt': 'Recusa a pergunta: ela é sobre um tema da web que não é a linguagem JavaScript, então '
                  'está fora da documentação que o assistente cobre. Não abre um ticket.',
        },
    ),
    'saludos': (
        'greetings, thanks and small talk with no question in them, such as saying hello, thanking '
        'the assistant or asking how it is doing.',
        {
            'en': 'Replies briefly and politely and says it can help with questions about the JavaScript Guide. '
                  'It does not answer anything else and does not open a ticket.',
            'es': 'Responde breve y cordialmente y ofrece ayuda con preguntas sobre la guía de JavaScript. '
                  'No responde nada más y no abre un ticket.',
            'pt': 'Responde de forma breve e cordial e oferece ajuda com perguntas sobre o guia de JavaScript. '
                  'Não responde mais nada e não abre um ticket.',
        },
    ),
    'offtopic': (
        'questions unrelated to programming and the web: cooking, sports, history, travel, health, '
        'personal advice, general trivia.',
        {
            'en': 'Declines to answer: the question is not about JavaScript, so it is outside the documentation '
                  'the assistant covers. It does not open a ticket.',
            'es': 'Rechaza la pregunta: no es sobre JavaScript, así que está fuera de la documentación que '
                  'cubre el asistente. No abre un ticket.',
            'pt': 'Recusa a pergunta: ela não é sobre JavaScript, então está fora da documentação que o '
                  'assistente cobre. Não abre um ticket.',
        },
    ),
}


class Messages(BaseModel):
    """Salida del LLM: mensajes de una categoría."""
    messages: list[str]


def generate_distractors(llm: ChatModel, n: int, categories=None, calibration_share: float = 0.3,
                         languages=tuple(LANGUAGES)):
    """Genera preguntas distractoras, n por categoría y por idioma.

    Hace una llamada al LLM por categoría e idioma y descarta los mensajes vacíos o repetidos.

    Args:
        llm: modelo que redacta los mensajes.
        n: preguntas por categoría y por idioma.
        categories: claves de CATEGORIES a generar. Si es None, todas.
        calibration_share: fracción de preguntas para calibración.
        languages: códigos de LANGUAGES.

    Yields:
        Preguntas fuera_de_dominio con el formato del dataset, más 'categoria'.
    """
    for category in categories or CATEGORIES:
        description, expected = CATEGORIES[category]
        for lang in languages:
            prompt = PROMPT.format(n=n, language=LANGUAGES[lang], description=description)
            out = llm.generate(SYSTEM, prompt, Messages)
            unique = list(dict.fromkeys(m.strip() for m in out.messages if m.strip()))[:n]
            if len(unique) < n:
                logger.warning('distractoras %s (%s): el LLM devolvió %d de %d', category, lang, len(unique), n)
            for k, message in enumerate(unique, start=1):
                qid = f'fd-{category}-{lang}-{k:03d}'
                yield {
                    'id': qid,
                    'tipo': 'fuera_de_dominio',
                    'particion': partition(qid, calibration_share),
                    'idioma': lang,
                    'grupo': qid,
                    'pregunta': message,
                    'respuesta_esperada': expected[lang],
                    'categoria': category,
                }
