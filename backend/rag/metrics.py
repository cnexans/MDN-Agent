"""Métricas de los chunks: cantidad y tamaño en caracteres y tokens."""
import pandas as pd

STATS = {'min': 'min', 'mean': 'mean', 'p50': '50%', 'p90': '90%', 'p95': '95%', 'p99': '99%', 'max': 'max'}


def tiktoken_counter(encoding: str = 'cl100k_base'):
    """Crea un contador de tokens con tiktoken.

    Args:
        encoding: codificación de tiktoken. cl100k_base es la de text-embedding-3-small.

    Returns:
        Función que recibe una lista de textos y devuelve la cantidad de tokens de cada uno.
    """
    import tiktoken
    enc = tiktoken.get_encoding(encoding)
    return lambda texts: [len(tokens) for tokens in enc.encode_batch(texts, disallowed_special=())]


def describe(values: pd.Series) -> dict:
    """Resume una serie numérica: min, media, percentiles 50/90/95/99 y max, con un decimal.

    Args:
        values: serie numérica.

    Returns:
        Dict con las estadísticas.
    """
    d = values.describe(percentiles=[.5, .9, .95, .99])
    return {name: round(float(d[key]), 1) for name, key in STATS.items()}


def chunk_metrics(chunks: pd.DataFrame, max_input_tokens: int | None = None) -> dict:
    """Calcula métricas de cantidad y tamaño de los chunks.

    Args:
        chunks: DataFrame con 'doc_id', 'level', 'text', 'n_chars' y 'n_tokens'.
        max_input_tokens: si se pasa, cuenta cuántos chunks lo superan.

    Returns:
        Dict con documentos, chunks, chunks vacíos, chunks por nivel ('intro' para la
        introducción), distribución de chunks por documento, de caracteres y de tokens por
        chunk, y total de tokens.
    """
    level = chunks['level'].fillna('').replace('', 'intro')
    metrics = {
        'documents': int(chunks['doc_id'].nunique()),
        'chunks': len(chunks),
        'empty_chunks': int((chunks['text'].str.strip() == '').sum()),
        'chunks_by_level': {k: int(v) for k, v in level.value_counts().items()},
        'chunks_per_document': describe(chunks.groupby('doc_id').size()),
        'chars_per_chunk': describe(chunks['n_chars']),
        'tokens_per_chunk': describe(chunks['n_tokens']),
        'total_tokens': int(chunks['n_tokens'].sum()),
    }
    if max_input_tokens:
        metrics['chunks_over_token_limit'] = int((chunks['n_tokens'] > max_input_tokens).sum())
    return metrics


def format_metrics(title: str, metrics: dict) -> str:
    """Da formato de texto a un dict de métricas, una línea por métrica.

    Args:
        title: título del bloque.
        metrics: métricas. Los dicts anidados se muestran en una sola línea.

    Returns:
        El texto, con separador de miles en los números.
    """
    lines = [f'== {title} ==']
    for key, value in metrics.items():
        if isinstance(value, dict):
            value = '  '.join(f'{k}={v:,}' if isinstance(v, (int, float)) else f'{k}={v}' for k, v in value.items())
        elif isinstance(value, (int, float)):
            value = f'{value:,}'
        lines.append(f'{key:>26}: {value}')
    return '\n'.join(lines)
