"""Variantes de preguntas con errores ortográficos, para simular disgrafia o tipeo apurado.

Los errores se hacen letra por letra: se agrega, se quita o se cambia una letra por otra al azar.
No usa el LLM: con la misma semilla, la variante es siempre la misma.
"""
import random
import string

OPERATIONS = ('agregar', 'quitar', 'cambiar')


def add_typos(text: str, rng: random.Random, rate: float = 0.05) -> str:
    """Introduce errores en las letras de un texto.

    Cada letra se altera con probabilidad rate: se le agrega otra letra al azar después, se la
    quita o se la cambia por otra distinta. Si ninguna letra sale elegida, se altera una, así la
    variante nunca es igual al original. Los demás caracteres (espacios, signos, dígitos) no se tocan.

    Args:
        text: texto original, en inglés.
        rng: generador aleatorio; fija qué letras y qué errores.
        rate: probabilidad de alterar cada letra (0 a 1).

    Returns:
        El texto con errores, o el mismo texto si no tiene letras.
    """
    letters = [i for i, ch in enumerate(text) if ch.isalpha()]
    if not letters:
        return text
    chosen = {i for i in letters if rng.random() < rate} or {rng.choice(letters)}
    out = []
    for i, ch in enumerate(text):
        if i not in chosen:
            out.append(ch)
            continue
        operation = rng.choice(OPERATIONS)
        if operation == 'quitar':
            continue
        options = string.ascii_lowercase if operation == 'agregar' else string.ascii_lowercase.replace(ch.lower(), '')
        letter = rng.choice(options)
        letter = letter.upper() if ch.isupper() else letter
        out.append(ch + letter if operation == 'agregar' else letter)
    return ''.join(out)


def typo_variants(rows, n: int, seed: int = 42, rate: float = 0.05):
    """Genera n variantes con errores de cada pregunta.

    Cada variante es una copia de la pregunta original con la misma respuesta esperada, los mismos
    chunks y la misma partición (así una pregunta y sus variantes no quedan repartidas entre
    calibración y prueba).

    Args:
        rows: preguntas con el formato del dataset.
        n: variantes por pregunta.
        seed: semilla; junto con el id de la pregunta fija los errores.
        rate: probabilidad de alterar cada letra.

    Yields:
        Preguntas con id '<id original>-typo<k>', más 'variacion_de' (id original) y
        'variacion' ('errores_ortograficos').
    """
    for row in rows:
        for k in range(1, n + 1):
            rng = random.Random(f'{seed}:{row["id"]}:{k}')
            yield {
                **row,
                'id': f'{row["id"]}-typo{k}',
                'pregunta': add_typos(row['pregunta'], rng, rate),
                'variacion_de': row['id'],
                'variacion': 'errores_ortograficos',
            }
