"""Barrido de top-k: mide la recuperación y la calidad de respuesta para varios k y elige el k óptimo.

    python -m evaluacion.topk_sweep                                   # v0_naive, partición calibracion
    python -m evaluacion.topk_sweep --ks 1 3 5 10 20 --answer-ks 3 5 10
    python -m evaluacion.topk_sweep --judges openai:gpt-6.1-terra openai:gpt-6.1-sol   # panel de jueces
    python -m evaluacion.topk_sweep --answer-ks                       # solo recuperación (sin LLM)
    python -m evaluacion.topk_sweep --system v0_naive --partition todas

Dos etapas:
1. Recuperación: recupera una sola vez el top-max(ks) de cada pregunta y calcula las métricas en cada
   corte k (a nivel chunk y a nivel documento). No usa el LLM, así que es barata.
2. Respuesta: para cada k de --answer-ks genera la respuesta con los primeros k chunks y la juzga
   (igual que evaluar.py). Mide si más contexto mejora o empeora la respuesta (lost in the middle,
   distractores).

El k óptimo es el que da la mayor corrección media en la etapa 2; entre los que quedan a menos de
--tolerance del mejor se elige el más chico (menos tokens y menos ruido). Sin etapa 2, se elige por
recall a nivel chunk con la misma regla.

Por defecto corre sobre la partición calibracion: el k se elige ahí y se confirma en prueba con
evaluar.py. Se asume que el ranking de max(ks) contiene al de cada k más chico (vale para la búsqueda
densa); una versión nueva del RAG se suma en backend/rag/versions.py.

Guarda en evaluacion/resultados/<fecha>_sweep_<sistema>/: config.json, retrieval.csv (una fila por
pregunta y k), answers_k<k>.jsonl, summary.json y report.md.
"""
import argparse
import hashlib
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from backend.llm.chat import create_chat
from backend.log import setup_logging
from evaluacion.evaluar import (DEFAULT_JUDGES, REPO_ROOT, VARIANTS, add_judge_columns, evaluate_question, git_version,
                                usage_diff, usage_snapshot)
from evaluacion.generation.files import write_jsonl
from evaluacion.metrics import RETRIEVAL_COLUMNS, SCORES, document_metrics, retrieval_metrics, summarize
from backend.rag.versions import DEFAULT_VERSION, VERSIONS

logger = logging.getLogger(__name__)

DEFAULT_KS = [1, 2, 3, 5, 8, 10, 15, 20, 30]
DEFAULT_ANSWER_KS = [3, 5, 8, 10, 15, 20, 30]


def retrieval_rows(questions: list[dict], retrieved: list, ks: list[int]) -> pd.DataFrame:
    """Métricas de recuperación de cada pregunta con chunks esperados, en cada corte k.

    Args:
        questions: preguntas del dataset.
        retrieved: chunks recuperados por pregunta (top-max(ks)), en el mismo orden.
        ks: cortes a medir.

    Returns:
        Una fila por pregunta y k, con tipo, idioma, origen, variante y las métricas.
    """
    rows = []
    for q, chunks in zip(questions, retrieved):
        if not q.get('chunk_ids'):
            continue
        ids, slugs = [c.chunk_id for c in chunks], [c.slug for c in chunks]
        for k in ks:
            row = {'k': k, 'id': q['id'], 'tipo': q['tipo'], 'idioma': q.get('idioma', ''),
                   'origen': q.get('origen', 'chunk'),
                   'variant': VARIANTS.get(q.get('variacion'), q.get('variacion') or 'original'),
                   **retrieval_metrics(ids, q['chunk_ids'], k)}
            if q.get('slugs'):
                row.update(document_metrics(slugs, q['slugs'], k))
            rows.append(row)
    return pd.DataFrame(rows)


def retrieval_summary(rows: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Media de las métricas de recuperación por k y por las columnas de by."""
    cols = [c for c in RETRIEVAL_COLUMNS if c in rows]
    out = rows.groupby(['k', *by])[cols].mean()
    out.insert(0, 'n', rows.groupby(['k', *by]).size())
    return out.round(3)


def pick_k(scores: pd.Series, tolerance: float) -> int:
    """El k más chico cuyo puntaje queda a menos de tolerance del mejor.

    Args:
        scores: puntaje por k (índice k).
        tolerance: diferencia máxima con el mejor puntaje.

    Returns:
        El k elegido.
    """
    return int(min(k for k, s in scores.items() if s >= scores.max() - tolerance))


def markdown(df: pd.DataFrame) -> str:
    """Tabla markdown de un DataFrame (con el índice como columnas), sin depender de tabulate."""
    df = df.reset_index()
    fmt = lambda v: '' if pd.isna(v) else (f'{v:.3f}' if isinstance(v, float) else str(v))
    lines = ['| ' + ' | '.join(map(str, df.columns)) + ' |', '|' + '---|' * len(df.columns)]
    lines += ['| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in df.itertuples(index=False)]
    return '\n'.join(lines)


def pivot(summary: pd.DataFrame, metric: str, by: str) -> pd.DataFrame:
    """Una métrica con k en las filas y los valores de by en las columnas."""
    return summary[metric].unstack(by)


def parse_args(argv=None):
    """Lee las opciones de la línea de comandos."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--system', choices=list(VERSIONS), default=DEFAULT_VERSION, help='versión del RAG a barrer')
    p.add_argument('--dataset', default='evaluacion/dataset.json')
    p.add_argument('--partition', choices=['prueba', 'calibracion', 'todas'], default='calibracion')
    p.add_argument('--ks', type=int, nargs='+', default=DEFAULT_KS, help='cortes para la recuperación')
    p.add_argument('--answer-ks', type=int, nargs='*', default=DEFAULT_ANSWER_KS,
                   help='cortes para generar y juzgar respuestas (vacío: solo recuperación)')
    p.add_argument('--judges', nargs='+', default=DEFAULT_JUDGES, metavar='PROVEEDOR:MODELO',
                   help='panel de jueces de las respuestas (ver evaluar.py)')
    p.add_argument('--tolerance', type=float, default=0.01, help='margen para preferir un k más chico')
    p.add_argument('--limit', type=int, default=None, help='usar solo las primeras N preguntas')
    p.add_argument('--workers', type=int, default=8, help='preguntas en paralelo')
    p.add_argument('--chroma-dir', default='data/chroma')
    p.add_argument('--collection', default=None)
    p.add_argument('--name', default=None, help='nombre de la corrida (por defecto, sweep_<sistema>)')
    p.add_argument('--results', default='evaluacion/resultados')
    return p.parse_args(argv)


def main(argv=None):
    """Corre el barrido, guarda los resultados y el reporte, e imprime el k elegido."""
    args = parse_args(argv)
    ks = sorted(set(args.ks) | set(args.answer_ks))
    load_dotenv(REPO_ROOT / '.env', override=True)
    dataset_bytes = Path(args.dataset).read_bytes()
    questions = json.loads(dataset_bytes)
    if args.partition != 'todas':
        questions = [q for q in questions if q['particion'] == args.partition]
    questions = questions[:args.limit]
    logger.info('%d preguntas (partición %s), ks %s, respuestas con ks %s', len(questions), args.partition,
                ks, args.answer_ks)

    rag = VERSIONS[args.system](args.chroma_dir, args.collection, k=max(ks))   # el resto, como la versión
    started = time.perf_counter()
    retrieved = rag.retrieve_many([q['pregunta'] for q in questions])
    rows = retrieval_rows(questions, retrieved, ks)
    retrieval = {
        'by_type': retrieval_summary(rows, ['tipo']),
        'by_origin': retrieval_summary(rows, ['tipo', 'origen']),
        'by_variant': retrieval_summary(rows, ['tipo', 'variant']),
        'by_language': retrieval_summary(rows, ['idioma']),
    }
    logger.info('recuperación medida (%.1f s)', time.perf_counter() - started)

    answers, answer_summaries, tokens, usage = {}, [], {}, {}
    if args.answer_ks:
        judges = [create_chat(spec, temperature=0) for spec in args.judges]
        models = {'generation': rag.llm, **{j.spec: j for j in judges}}
        judge_tokens = lambda: sum(j.tokens_used for j in judges)
        for k in sorted(args.answer_ks):
            before = (rag.llm.tokens_used, judge_tokens())
            usage_before = usage_snapshot(models)
            with ThreadPoolExecutor(args.workers) as pool:
                results = pd.DataFrame(list(pool.map(lambda qc: evaluate_question(qc[0], qc[1][:k], rag, judges, k),
                                                     zip(questions, retrieved))))
            results = add_judge_columns(results.drop(columns='contexts', errors='ignore'), args.judges)
            answers[k] = results
            tokens[k] = {'generation': rag.llm.tokens_used - before[0], 'judge': judge_tokens() - before[1]}
            usage[k] = usage_diff(usage_snapshot(models), usage_before)
            ok = results[results['error'].isna()] if 'error' in results else results
            answer_summaries.append(summarize(ok, ['tipo']).assign(k=k).set_index('k', append=True)
                                    .reorder_levels(['k', 'tipo']))
            logger.info('k=%d: corrección %.3f (%d errores)', k, ok['verdict'].map(SCORES).mean(), len(results) - len(ok))
    answer_by_type = pd.concat(answer_summaries) if answer_summaries else None

    if answers:
        overall = pd.Series({k: r['verdict'].map(SCORES).mean() for k, r in answers.items()})  # errores: NaN, no cuentan
        best_k, criterion = pick_k(overall, args.tolerance), 'correctness'
    else:
        overall = rows.groupby('k')['recall'].mean()
        best_k, criterion = pick_k(overall, args.tolerance), 'recall'
    duration = time.perf_counter() - started

    run_dir = Path(args.results) / f'{datetime.now():%Y%m%d-%H%M%S}_{args.name or "sweep_" + args.system}'
    run_dir.mkdir(parents=True)
    system = rag.describe()
    config = {
        'date': datetime.now().isoformat(timespec='seconds'),
        'version': git_version(),
        'system': system['system'],
        'embedding_model': system['embedding_model'],
        'generation_model': system['generation_model'],
        'generation_temperature': system['generation_temperature'],
        'chunker': system.get('chunker'),
        'collection': system['collection'],
        'min_score': system.get('min_score'),
        'judges': args.judges if answers else None,
        'dataset': args.dataset,
        'dataset_sha256': hashlib.sha256(dataset_bytes).hexdigest(),
        'partition': args.partition,
        'questions': len(questions),
        'ks': ks,
        'answer_ks': sorted(args.answer_ks),
        'tolerance': args.tolerance,
        'criterion': criterion,
        'scores': {int(k): round(float(v), 3) for k, v in overall.items()},
        'best_k': best_k,
        'tokens': {'embeddings': system['tokens']['embeddings'], 'by_k': tokens},
        'usage_by_k': usage,
        'duration_s': round(duration, 1),
    }
    (run_dir / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    rows.to_csv(run_dir / 'retrieval.csv', index=False)
    for k, results in answers.items():
        write_jsonl(run_dir / f'answers_k{k}.jsonl', results.astype(object).where(results.notna(), None).to_dict('records'))
    tables = {**retrieval, **({'answers_by_type': answer_by_type} if answer_by_type is not None else {})}
    (run_dir / 'summary.json').write_text(json.dumps(
        {name: df.reset_index().pipe(lambda d: d.astype(object).where(d.notna(), None)).to_dict('records')
         for name, df in tables.items()}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    report = render_report(config, retrieval, answer_by_type)
    (run_dir / 'report.md').write_text(report, encoding='utf-8')
    print(report)
    logger.info('k óptimo: %d (por %s). Barrido guardado en %s (%.1f s)', best_k, criterion, run_dir, duration)
    return config


def render_report(config: dict, retrieval: dict, answer_by_type: pd.DataFrame | None) -> str:
    """Reporte en markdown del barrido."""
    by_type, by_origin = retrieval['by_type'], retrieval['by_origin']
    parts = [
        f"# Barrido de top-k: {config['system']}",
        f"Partición `{config['partition']}`, {config['questions']} preguntas, dataset `{config['dataset']}` "
        f"(sha256 `{config['dataset_sha256'][:12]}`), versión `{config['version']}`.",
        f"**k óptimo: {config['best_k']}** — el k más chico cuya {config['criterion']} media queda a menos de "
        f"{config['tolerance']} de la mejor. Puntaje por k: "
        + ', '.join(f'k={k}: {v:.3f}' for k, v in config['scores'].items()) + '.',
        '## Recuperación por tipo (nivel chunk)',
        '### Recall@k', markdown(pivot(by_type, 'recall', 'tipo')),
        '### Hit@k', markdown(pivot(by_type, 'hit', 'tipo')),
        '### MRR@k', markdown(pivot(by_type, 'mrr', 'tipo')),
        '### Precision@k', markdown(pivot(by_type, 'precision', 'tipo')),
        '## Recuperación a nivel documento (un chunk cuenta si es de un documento esperado)',
        markdown(pivot(by_type, 'doc_recall', 'tipo')) if 'doc_recall' in by_type else '(sin slugs)',
        '## Recall@k por origen de la pregunta (chunk: viendo el chunk; titulo: viendo solo el título)',
        markdown(by_origin['recall'].unstack(['tipo', 'origen'])),
        '## Recall@k por variante',
        markdown(retrieval['by_variant']['recall'].unstack(['tipo', 'variant'])),
        '## Recall@k por idioma',
        markdown(pivot(retrieval['by_language'], 'recall', 'idioma')),
    ]
    if answer_by_type is not None:
        parts += [
            '## Respuestas por k',
            '### Corrección media (correct=1, partial=0.5)', markdown(pivot(answer_by_type, 'correctness', 'tipo')),
            '### % correctas', markdown(pivot(answer_by_type, 'correct', 'tipo')),
            '### % citas válidas', markdown(pivot(answer_by_type, 'valid_citations', 'tipo')),
            '### Tokens por k',
            markdown(pd.DataFrame(config['tokens']['by_k']).T.rename_axis('k')),
        ]
    return '\n\n'.join(parts) + '\n'


if __name__ == '__main__':
    setup_logging()
    main()
