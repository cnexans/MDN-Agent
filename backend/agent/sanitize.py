"""Saneamiento determinista (sin LLM) de la entrada y de la salida del agente, contra la inyección de prompts.

- sanitize_input: antes del grafo, sobre el prompt y el history. Saca de la prosa lo que el usuario no necesita
  para preguntar sobre JavaScript y que un ataque usa para meter contenido en la respuesta: URLs, direcciones de
  email, imágenes y links en Markdown (de un link queda el texto), imágenes y comentarios HTML (donde se esconden
  instrucciones).
- sanitize_output: antes de devolver la respuesta. Deja solo los links, imágenes y direcciones de email de los
  dominios permitidos (developer.mozilla.org) y saca las imágenes y comentarios HTML. Cubre lo que el saneamiento de la entrada no ve:
  lo que el modelo agrega por su cuenta o copia de un chunk.

El código (bloques ``` y `en línea`) no se toca: una pregunta con un snippet que usa una URL es legítima, y una
URL dentro de un bloque de código no se renderiza como link ni se carga.
"""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = ('developer.mozilla.org',)

CODE = re.compile(r'```.*?```|`[^`\n]*`', re.DOTALL)
HTML_COMMENT = re.compile(r'<!--.*?(?:-->|$)', re.DOTALL)
HTML_IMAGE = re.compile(r'<img\b[^>]*>', re.IGNORECASE)
MD_IMAGE = re.compile(r'!\[([^\]]*)\]\(\s*<?([^)\s>]*)>?[^)]*\)')
MD_LINK = re.compile(r'\[([^\]]*)\]\(\s*<?([^)\s>]*)>?[^)]*\)')
URL = re.compile(r'(?:https?://|www\.)[^\s<>"\'`)\]]+', re.IGNORECASE)
EMAIL = re.compile(r'[\w.+-]+@((?:[\w-]+\.)+[a-z]{2,})', re.IGNORECASE)


def allowed(url: str, domains=ALLOWED_DOMAINS) -> bool:
    """Si la URL es https/http de uno de los dominios permitidos (o un subdominio)."""
    host = (urlparse(url if '://' in url else f'https://{url}').hostname or '').lower()
    return any(host == d or host.endswith(f'.{d}') for d in domains)


def outside_code(text: str, fn) -> str:
    """Aplica fn a la prosa y deja los bloques de código como están."""
    out, last = [], 0
    for m in CODE.finditer(text):
        out += [fn(text[last:m.start()]), m.group(0)]
        last = m.end()
    out.append(fn(text[last:]))
    return ''.join(out)


def tidy(text: str) -> str:
    """Espacios que quedan al sacar algo: sin dobles espacios ni espacios antes de la puntuación."""
    text = re.sub(r'[ \t]{2,}', ' ', text)
    return re.sub(r' +([.,;:!?])', r'\1', text)


def clean_input_prose(text: str) -> str:
    """sanitize_input sobre un tramo de prosa."""
    text = HTML_COMMENT.sub('', text)
    text = HTML_IMAGE.sub('', text)
    text = MD_IMAGE.sub('', text)
    text = MD_LINK.sub(r'\1', text)
    text = URL.sub('', text)
    return tidy(EMAIL.sub('', text))


def sanitize_input(text: str) -> str:
    """El mensaje del usuario sin URLs, emails, imágenes, links ni comentarios HTML fuera del código."""
    return outside_code(text, clean_input_prose).strip()


def clean_output_prose(text: str, domains=ALLOWED_DOMAINS) -> str:
    """sanitize_output sobre un tramo de prosa."""
    text = HTML_COMMENT.sub('', text)
    text = HTML_IMAGE.sub('', text)
    text = MD_IMAGE.sub(lambda m: m.group(0) if allowed(m.group(2), domains) else '', text)
    text = MD_LINK.sub(lambda m: m.group(0) if allowed(m.group(2), domains) else m.group(1), text)
    text = URL.sub(lambda m: m.group(0) if allowed(m.group(0), domains) else '', text)
    text = EMAIL.sub(lambda m: m.group(0) if allowed(m.group(1), domains) else '', text)
    return tidy(text)


def sanitize_output(text: str, domains=ALLOWED_DOMAINS) -> str:
    """La respuesta con links, imágenes y emails solo de los dominios permitidos y sin HTML de imágenes ni
    comentarios, fuera del código."""
    return outside_code(text, lambda t: clean_output_prose(t, domains)).strip()
