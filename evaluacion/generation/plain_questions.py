"""Preguntas sin términos técnicos: se responden con un chunk, pero no nombran la API ni el concepto.

Un desarrollador que no conoce el nombre de lo que busca describe lo que quiere hacer con palabras de
todos los días ("¿cómo guardo una lista de cosas sin que se repitan?" en vez de "¿cómo uso Set?"). Estas
preguntas prueban si la recuperación encuentra el chunk por el significado y no por las palabras clave.

Por cada chunk, el LLM escribe la pregunta en cada idioma con su respuesta esperada (la respuesta sí puede
usar términos técnicos). Después un control automático rechaza la pregunta si contiene:
- un término técnico de TERMS (palabras clave y objetos de JavaScript, y jerga de programación en inglés,
  español y portugués, por ejemplo map, set, array, promesa, objeto),
- un identificador que aparece en el código del chunk (por ejemplo WeakMap o Array.prototype.map),
- caracteres de código (`, =>, (), {, }, ;).
Si la rechaza, se le pide una vez más al LLM con las palabras que tiene que evitar; si vuelve a fallar,
se descarta. Las preguntas son single_chunk con 'origen': 'sin_terminos' y el chunk de origen como
chunk esperado.
"""
import logging
import re

import pandas as pd

from backend.llm.chat import ChatModel
from evaluacion.generation.questions import LANGUAGE_RULES, SYSTEM, by_language, language_list, multilingual_schema

logger = logging.getLogger(__name__)

# Palabras clave y objetos de JavaScript, y jerga de programación. Se comparan sin distinguir mayúsculas,
# como palabra entera y con plural opcional. Quedan afuera las palabras clave que son palabras comunes
# del inglés (for, in, if, new, return, get, delete...): prohibirlas haría imposible escribir la pregunta.
TERMS = {
    'javascript_keywords': [
        'async', 'await', 'const', 'let', 'var', 'typeof', 'instanceof', 'null', 'undefined', 'NaN', 'yield',
        'function', 'class', 'extends', 'super', 'switch', 'catch', 'throw', 'export', 'import', 'debugger',
    ],
    'javascript_objects': [
        'map', 'set', 'weakmap', 'weakset', 'array', 'object', 'string', 'number', 'boolean', 'bigint', 'symbol',
        'promise', 'json', 'regexp', 'regex', 'proxy', 'reflect', 'temporal', 'intl', 'typed array', 'buffer',
        'iterator', 'iterable', 'generator', 'getter', 'setter', 'prototype', 'constructor', 'dom', 'api',
    ],
    'jargon_en': [
        'method', 'property', 'instance', 'variable', 'constant', 'loop', 'callback', 'closure', 'scope',
        'hoisting', 'module', 'operator', 'expression', 'statement', 'syntax', 'keyword', 'parameter',
        'argument', 'index', 'exception', 'integer', 'float', 'regular expression', 'enumerable', 'recursion',
        'event loop', 'element', 'data structure', 'data type', 'primitive',
    ],
    'jargon_es': [
        'arreglo', 'objeto', 'cadena', 'función', 'funciones', 'método', 'propiedad', 'propiedades', 'prototipo',
        'clase', 'instancia', 'constante', 'bucle', 'iterador', 'iterar', 'generador', 'promesa', 'clausura',
        'módulo', 'operador', 'expresión', 'sentencia', 'sintaxis', 'parámetro', 'argumento', 'índice',
        'excepción', 'entero', 'expresión regular', 'conjunto', 'mapa', 'estructura de datos', 'tipo de dato',
        'primitivo', 'elemento',
    ],
    'jargon_pt': [
        'objeto', 'função', 'funções', 'método', 'propriedade', 'protótipo', 'classe', 'instância', 'variável',
        'variáveis', 'constante', 'laço', 'iterador', 'iterável', 'gerador', 'promessa', 'escopo', 'módulo',
        'operador', 'expressão', 'sintaxe', 'parâmetro', 'argumento', 'índice', 'exceção', 'inteiro',
        'expressão regular', 'conjunto', 'mapa', 'estrutura de dados', 'tipo de dado', 'primitivo', 'elemento',
    ],
}
CODE_CHARS = ['`', '=>', '()', '{', '}', '[]', ';', '===']

PLAIN_PROMPT = """Document: {title} ({slug})
Section: {heading}

<chunk>
{text}
</chunk>

Write ONE question that is fully answered by this chunk, asked by someone who does NOT know the technical
names: they describe what they want to do or what happens, in everyday words.
Rules for the question:
- Do NOT use any keyword, API, object, method, property or identifier of the language, nor programming
  jargon (for example: array, object, function, method, loop, promise, map, set, string, variable, class,
  callback, operator, index, or their translations). You may say that they are working in JavaScript.
- No code, no backticks, no symbols such as => or ().
- It must still be specific: someone who knows JavaScript should be able to tell exactly what the chunk
  answers (for example "how can I keep a list of things where each one appears only once, and check quickly
  if something is already there?" instead of "how do I use Set?").
- Words to avoid in this case: {avoid}.
The expected answer is 1 to 3 sentences, supported only by the chunk, and it MAY use technical names.
If the chunk cannot be asked about without technical names (only links, a compatibility table, a stub,
pure syntax), set answerable to false.""" + LANGUAGE_RULES.replace(
    '- Keep code, API names and identifiers (for example Array.prototype.map, async/await) unchanged.',
    '- In the answers, keep code, API names and identifiers unchanged. The questions have none.')

RETRY_PROMPT = """{prompt}

Your previous questions used words that are not allowed: {violations}. Write them again without those
words (describe the idea in everyday words instead)."""


def term_pattern(term: str) -> re.Pattern:
    """Expresión que encuentra el término como palabra entera, sin mayúsculas y con plural opcional."""
    return re.compile(rf'(?<!\w){re.escape(term)}(?:s|es)?(?!\w)', re.IGNORECASE)


TERM_PATTERNS = {term: term_pattern(term) for terms in TERMS.values() for term in terms}


def code_identifiers(text: str) -> set[str]:
    """Identificadores del código del chunk que delatan la API: los que están entre backticks o en bloques de
    código y tienen mayúscula, punto, _ o $ (WeakMap, Array.prototype.map, Symbol.iterator, __proto__)."""
    spans = re.findall(r'```.*?```|`[^`\n]+`', text, flags=re.DOTALL)
    found = set()
    for span in spans:
        for token in re.findall(r'[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*', span):
            if any(c.isupper() for c in token) or any(c in token for c in '._$'):
                found.add(token)
                found.update(part for part in token.split('.') if any(c.isupper() for c in part))
    return found


def violations(question: str, identifiers: set[str]) -> list[str]:
    """Términos técnicos, identificadores del chunk y caracteres de código que aparecen en la pregunta."""
    found = [term for term, pattern in TERM_PATTERNS.items() if pattern.search(question)]
    found += [ident for ident in identifiers if term_pattern(ident).search(question)]
    found += [chars for chars in CODE_CHARS if chars in question]
    return sorted(set(found))


def generate_plain(pool: pd.DataFrame, llm: ChatModel, n: int, seed: int = 42, calibration_share: float = 0.3,
                   languages=('en', 'es', 'pt')):
    """Genera n preguntas sin términos técnicos (una por chunk), en cada idioma.

    Args:
        pool: chunks aptos (ver questions.eligible).
        llm: modelo que escribe las preguntas.
        n: cantidad de preguntas a aceptar, sin contar idiomas (salen n × len(languages) filas).
        seed: semilla del orden de los chunks (se usa seed + 1 para no repetir los de single_chunk).
        calibration_share: fracción de preguntas para calibración.
        languages: códigos de idioma.

    Yields:
        Preguntas con el formato del dataset, una por idioma, más 'origen' ('sin_terminos').
    """
    schema = multilingual_schema(languages)
    accepted = unanswerable = rejected = 0
    for chunk in pool.sample(frac=1, random_state=seed + 1).itertuples():
        if accepted >= n:
            break
        identifiers = code_identifiers(chunk.text)
        avoid = ', '.join(sorted(identifiers)) or 'the names of the APIs shown in the chunk'
        prompt = PLAIN_PROMPT.format(title=chunk.title, slug=chunk.slug, heading=chunk.heading or '-',
                                     text=chunk.text.strip(), avoid=avoid, languages=language_list(languages))
        out = llm.generate(SYSTEM, prompt, schema)
        if not out.answerable:
            unanswerable += 1
            continue
        found = sorted({v for lang in languages for v in violations(getattr(out, lang).question, identifiers)})
        if found:
            out = llm.generate(SYSTEM, RETRY_PROMPT.format(prompt=prompt, violations=', '.join(found)), schema)
            found = sorted({v for lang in languages for v in violations(getattr(out, lang).question, identifiers)})
            if not out.answerable or found:
                rejected += 1
                logger.info('sin_terminos: %s descartada, usa %s', chunk.id, found)
                continue
        accepted += 1
        yield from by_language(out, f'pl-{chunk.id}', 'single_chunk', languages, calibration_share,
                               chunk_ids=[chunk.id], documento=chunk.doc_id, slugs=[chunk.slug],
                               origen='sin_terminos')
    logger.info('sin_terminos: %d aceptadas, %d sin pregunta posible, %d descartadas por usar términos técnicos',
                accepted, unanswerable, rejected)
