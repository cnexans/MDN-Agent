"""Métricas de recuperación por pregunta y agregación de resultados."""
import math

import pandas as pd

# veredicto del juez -> puntaje de corrección
SCORES = {'correct': 1.0, 'partial': 0.5, 'incorrect': 0.0}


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


RAGAS_COLUMNS = ('ragas_faithfulness', 'ragas_answer_relevancy', 'ragas_context_precision', 'ragas_context_recall')
RETRIEVAL_COLUMNS = ('hit', 'recall', 'precision', 'mrr', 'ndcg', 'doc_hit', 'doc_recall')


def document_metrics(retrieved_slugs: list[str], relevant_slugs: list[str], k: int) -> dict:
    """Métricas de recuperación a nivel documento: un chunk cuenta si es de un documento esperado.

    Atenúa el sesgo de etiquetar solo el chunk de origen: si se recupera otro chunk del mismo documento
    que también responde, a nivel chunk cuenta como fallo y a nivel documento como acierto.

    Args:
        retrieved_slugs: slug del documento de cada chunk recuperado, en orden.
        relevant_slugs: slugs de los documentos esperados.
        k: corte del ranking.

    Returns:
        Dict con doc_hit y doc_recall (entre 0 y 1).
    """
    top = set(retrieved_slugs[:k])
    relevant = set(relevant_slugs)
    found = len(top & relevant)
    return {'doc_hit': float(found > 0), 'doc_recall': found / len(relevant) if relevant else 0.0}


def summarize(results: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Resume los resultados por grupo.

    Args:
        results: una fila por pregunta, con 'verdict', 'valid_citations' y, para las preguntas con
            chunks esperados, las columnas de retrieval_metrics.
        by: columnas por las que agrupar, por ejemplo ['tipo'].

    Returns:
        Por grupo: n, corrección media (correct=1, partial=0.5), % de cada veredicto, % de citas
        válidas y las métricas de recuperación medias (vacías si el grupo no tiene chunks esperados).
    """
    df = results.assign(
        correctness=results['verdict'].map(SCORES),
        correct=results['verdict'].eq('correct'),
        partial=results['verdict'].eq('partial'),
        incorrect=results['verdict'].eq('incorrect'),
    )
    metric_cols = [c for c in (*RETRIEVAL_COLUMNS, *RAGAS_COLUMNS) if c in df]
    judge_cols = [c for c in df if c.startswith('judge:')] + (['judge_agreement'] if 'judge_agreement' in df else [])
    cols = ['correctness', 'correct', 'partial', 'incorrect', 'valid_citations', *judge_cols, *metric_cols]
    out = df.groupby(by)[cols].mean()
    out.insert(0, 'n', df.groupby(by).size())
    return out.round(3)
