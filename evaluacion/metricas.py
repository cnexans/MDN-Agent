"""Métricas de recuperación por pregunta y agregación de resultados."""
import math

import pandas as pd

# veredicto del juez -> puntaje de corrección
PUNTAJE = {'correcta': 1.0, 'parcial': 0.5, 'incorrecta': 0.0}


def retrieval_metrics(retrieved: list[str], relevant: list[str], k: int) -> dict:
    """Métricas de recuperación de una pregunta sobre el top-k.

    Args:
        retrieved: chunk_ids recuperados, en orden.
        relevant: chunk_ids esperados.
        k: corte del ranking.

    Returns:
        Dict con hit, recall, precision, mrr y ndcg (todos entre 0 y 1).
    """
    top = retrieved[:k]
    relevant = set(relevant)
    hits = [cid in relevant for cid in top]
    first = next((i for i, h in enumerate(hits, start=1) if h), None)
    dcg = sum(1 / math.log2(i + 1) for i, h in enumerate(hits, start=1) if h)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return {
        'hit': float(any(hits)),
        'recall': sum(hits) / len(relevant) if relevant else 0.0,
        'precision': sum(hits) / k,
        'mrr': 1 / first if first else 0.0,
        'ndcg': dcg / ideal if ideal else 0.0,
    }


def summarize(results: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Resume los resultados por grupo.

    Args:
        results: una fila por pregunta, con 'veredicto', 'citas_validas' y, para las preguntas con
            chunks esperados, las columnas de retrieval_metrics.
        by: columnas por las que agrupar, por ejemplo ['tipo'].

    Returns:
        Por grupo: n, corrección media (correcta=1, parcial=0.5), % de cada veredicto, % de citas
        válidas y las métricas de recuperación medias (vacías si el grupo no tiene chunks esperados).
    """
    df = results.assign(
        correccion=results['veredicto'].map(PUNTAJE),
        correcta=results['veredicto'].eq('correcta'),
        parcial=results['veredicto'].eq('parcial'),
        incorrecta=results['veredicto'].eq('incorrecta'),
    )
    metric_cols = [c for c in ('hit', 'recall', 'precision', 'mrr', 'ndcg') if c in df]
    cols = ['correccion', 'correcta', 'parcial', 'incorrecta', 'citas_validas', *metric_cols]
    out = df.groupby(by)[cols].mean()
    out.insert(0, 'n', df.groupby(by).size())
    return out.round(3)
