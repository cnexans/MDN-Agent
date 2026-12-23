"""Barrido del umbral de relevancia: elige la similitud mínima que tiene que tener un chunk para entrar al contexto.

    python -m evaluacion.threshold_sweep                                  # versión por defecto, con su k, partición calibracion
    python -m evaluacion.threshold_sweep --answer-thresholds              # solo la etapa sin LLM
    python -m evaluacion.threshold_sweep --k 15 --judges openai:gpt-6.1-terra openai:gpt-6.1-sol

Con el umbral se descartan los chunks con similitud coseno menor; si no queda ninguno, el modelo recibe
el contexto vacío y debe decir que la documentación no cubre la pregunta. Sirve sobre todo para las
preguntas fuera_de_dominio, que con top-k siempre reciben k chunks aunque no tengan nada que ver.

Dos etapas:
1. Sin LLM: recupera una vez el top-k de cada pregunta y, para cada umbral de --thresholds, mide qué
   fracción de las preguntas fuera_de_dominio se queda sin contexto (rechazo correcto), qué fracción de
   las del dominio se queda sin contexto (rechazo erróneo), cuántos chunks quedan y el recall que queda.
2. Respuesta: para cada umbral de --answer-thresholds genera la respuesta con los chunks que pasan el
   umbral y la juzga con el panel de jueces (igual que evaluar.py).

El umbral elegido es el de mayor corrección media en la etapa 2; entre los que quedan a menos de
--tolerance del mejor, se elige el más bajo (el que descarta menos contexto). Sin etapa 2, el que
maximiza (rechazo correcto − rechazo erróneo).

Guarda en evaluacion/resultados/<fecha>_threshold_<sistema>/: config.json, scores.csv (similitud del
primer chunk de cada pregunta), gating.csv (etapa 1), answers_t<umbral>.jsonl, summary.json y report.md.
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
from backend.rag.retrieval import filter_by_score
from backend.rag.versions import DEFAULT_VERSION, VERSIONS
from evaluacion.evaluar import (DEFAULT_JUDGES, REPO_ROOT, add_judge_columns, evaluate_question, git_version,
                                usage_diff, usage_snapshot)
from evaluacion.generation.files import write_jsonl
from evaluacion.metrics import SCORES, summarize
from evaluacion.topk_sweep import markdown

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLDS = [0.0, 0.2, 0.25, 0.3, 0.325, 0.35, 0.375, 0.4, 0.425, 0.45, 0.5]
DEFAULT_ANSWER_THRESHOLDS = [0.0, 0.3, 0.35, 0.4, 0.45]


def gating_table(questions: list[dict], retrieved: list, thresholds: list[float]) -> pd.DataFrame:
    """Etapa 1: efecto de cada umbral sin generar respuestas.

    Args:
        questions: preguntas del dataset.
        retrieved: top-k de cada pregunta, en el mismo orden.
        thresholds: umbrales a medir.

    Returns:
        Una fila por umbral: rechazo correcto (fuera_de_dominio sin contexto), rechazo erróneo (preguntas
        del dominio sin contexto), chunks medios que quedan y recall medio de los chunks esperados.
    """
    rows = []
    in_domain = [bool(q.get('chunk_ids')) for q in questions]
    for t in thresholds:
        kept = [filter_by_score(chunks, t) for chunks in retrieved]
        empty = [not k for k in kept]
        recalls = [len({c.chunk_id for c in k} & set(q['chunk_ids'])) / len(q['chunk_ids'])
                   for q, k in zip(questions, kept) if q.get('chunk_ids')]
        n_in, n_out = sum(in_domain), len(questions) - sum(in_domain)
        rows.append({
            'threshold': t,
            'correct_rejection': sum(e for e, d in zip(empty, in_domain) if not d) / n_out if n_out else None,
            'false_rejection': sum(e for e, d in zip(empty, in_domain) if d) / n_in if n_in else None,
            'chunks_in_domain': sum(len(k) for k, d in zip(kept, in_domain) if d) / n_in if n_in else None,
            'chunks_out_of_domain': sum(len(k) for k, d in zip(kept, in_domain) if not d) / n_out if n_out else None,
            'recall': sum(recalls) / len(recalls) if recalls else None,
        })
    return pd.DataFrame(rows).set_index('threshold').round(3)


def pick_threshold(scores: pd.Series, tolerance: float) -> float:
    """El umbral más bajo cuyo puntaje queda a menos de tolerance del mejor."""
    return float(min(t for t, s in scores.items() if s >= scores.max() - tolerance))


def label(t: float) -> str:
    """Umbral como texto para nombres de archivo: 0.35 -> '0.35'."""
    return f'{t:g}'


def parse_args(argv=None):
    """Lee las opciones de la línea de comandos."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--system', choices=list(VERSIONS), default=DEFAULT_VERSION, help='versión del RAG')
    p.add_argument('--dataset', default='evaluacion/dataset.json')
    p.add_argument('--partition', choices=['prueba', 'calibracion', 'todas'], default='calibracion')
    p.add_argument('--k', type=int, default=None, help='chunks recuperados antes de aplicar el umbral (por defecto, los de la versión)')
    p.add_argument('--thresholds', type=float, nargs='+', default=DEFAULT_THRESHOLDS, help='umbrales de la etapa 1')
    p.add_argument('--answer-thresholds', type=float, nargs='*', default=DEFAULT_ANSWER_THRESHOLDS,
                   help='umbrales para generar y juzgar respuestas (vacío: solo la etapa 1)')
    p.add_argument('--judges', nargs='+', default=DEFAULT_JUDGES, metavar='PROVEEDOR:MODELO')
    p.add_argument('--tolerance', type=float, default=0.01, help='margen para preferir un umbral más bajo')
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--chroma-dir', default='data/chroma')
    p.add_argument('--collection', default=None)
    p.add_argument('--name', default=None, help='nombre de la corrida (por defecto, threshold_<sistema>)')
    p.add_argument('--results', default='evaluacion/resultados')
    return p.parse_args(argv)


def main(argv=None):
    """Corre el barrido, guarda los resultados y el reporte, y devuelve la configuración con el umbral elegido."""
    args = parse_args(argv)
    load_dotenv(REPO_ROOT / '.env', override=True)
    dataset_bytes = Path(args.dataset).read_bytes()
    questions = json.loads(dataset_bytes)
    if args.partition != 'todas':
        questions = [q for q in questions if q['particion'] == args.partition]
    questions = questions[:args.limit]
    thresholds = sorted(set(args.thresholds) | set(args.answer_thresholds))
    rag = VERSIONS[args.system](args.chroma_dir, args.collection, k=args.k, min_score=0)   # sin umbral: se aplica acá
    logger.info('%d preguntas (partición %s), k=%d, umbrales %s', len(questions), args.partition, rag.k, thresholds)
    started = time.perf_counter()
    retrieved = rag.retrieve_many([q['pregunta'] for q in questions])
    gating = gating_table(questions, retrieved, thresholds)
    scores = pd.DataFrame([{'id': q['id'], 'tipo': q['tipo'], 'categoria': q.get('categoria'),
                            'in_domain': bool(q.get('chunk_ids')), 'top1': chunks[0].score if chunks else None}
                           for q, chunks in zip(questions, retrieved)])

    answers, summaries, tokens, usage = {}, [], {}, {}
    if args.answer_thresholds:
        judges = [create_chat(spec, temperature=0) for spec in args.judges]
        models = {'generation': rag.llm, **{j.spec: j for j in judges}}
        judge_tokens = lambda: sum(j.tokens_used for j in judges)
        for t in sorted(args.answer_thresholds):
            before = (rag.llm.tokens_used, judge_tokens())
            usage_before = usage_snapshot(models)
            kept = [filter_by_score(chunks, t) for chunks in retrieved]
            with ThreadPoolExecutor(args.workers) as pool:
                results = pd.DataFrame(list(pool.map(lambda qc: evaluate_question(qc[0], qc[1], rag, judges, rag.k),
                                                     zip(questions, kept))))
            results = add_judge_columns(results.drop(columns='contexts', errors='ignore'), args.judges)
            answers[t] = results
            tokens[label(t)] = {'generation': rag.llm.tokens_used - before[0], 'judge': judge_tokens() - before[1]}
            usage[label(t)] = usage_diff(usage_snapshot(models), usage_before)
            ok = results[results['error'].isna()] if 'error' in results else results
            summaries.append(summarize(ok, ['tipo']).assign(threshold=t).set_index('threshold', append=True)
                             .reorder_levels(['threshold', 'tipo']))
            logger.info('umbral %s: corrección %.3f', label(t), ok['verdict'].map(SCORES).mean())

    if answers:
        overall = pd.Series({t: r['verdict'].map(SCORES).mean() for t, r in answers.items()})
        best, criterion = pick_threshold(overall, args.tolerance), 'correctness'
    else:
        overall = gating['correct_rejection'] - gating['false_rejection']
        best, criterion = float(overall.idxmax()), 'correct_rejection - false_rejection'
    duration = time.perf_counter() - started

    run_dir = Path(args.results) / f'{datetime.now():%Y%m%d-%H%M%S}_{args.name or "threshold_" + args.system}'
    run_dir.mkdir(parents=True)
    system = rag.describe()
    config = {
        'date': datetime.now().isoformat(timespec='seconds'),
        'version': git_version(),
        **{key: system.get(key) for key in ('system', 'embedding_model', 'generation_model', 'generation_temperature',
                                             'chunker', 'collection')},
        'judges': args.judges if answers else None,
        'dataset': args.dataset,
        'dataset_sha256': hashlib.sha256(dataset_bytes).hexdigest(),
        'partition': args.partition,
        'questions': len(questions),
        'k': rag.k,
        'thresholds': thresholds,
        'answer_thresholds': sorted(args.answer_thresholds),
        'tolerance': args.tolerance,
        'criterion': criterion,
        'scores': {label(t): round(float(v), 3) for t, v in overall.items()},
        'best_threshold': best,
        'tokens': {'embeddings': system['tokens']['embeddings'], 'by_threshold': tokens},
        'usage_by_threshold': usage,
        'duration_s': round(duration, 1),
    }
    (run_dir / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    scores.to_csv(run_dir / 'scores.csv', index=False)
    gating.to_csv(run_dir / 'gating.csv')
    for t, results in answers.items():
        write_jsonl(run_dir / f'answers_t{label(t)}.jsonl', results.astype(object).where(results.notna(), None).to_dict('records'))
    by_type = pd.concat(summaries) if summaries else None
    tables = {'gating': gating, **({'answers_by_type': by_type} if by_type is not None else {})}
    (run_dir / 'summary.json').write_text(json.dumps(
        {name: df.reset_index().pipe(lambda d: d.astype(object).where(d.notna(), None)).to_dict('records')
         for name, df in tables.items()}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    report = render_report(config, gating, scores, by_type)
    (run_dir / 'report.md').write_text(report, encoding='utf-8')
    print(report)
    logger.info('umbral elegido: %s (por %s). Barrido guardado en %s (%.1f s)', label(best), criterion, run_dir, duration)
    return config


def render_report(config: dict, gating: pd.DataFrame, scores: pd.DataFrame, by_type: pd.DataFrame | None) -> str:
    """Reporte en markdown del barrido."""
    top1 = scores.groupby(scores['categoria'].fillna(scores['tipo']))['top1'].describe()[['count', 'min', '50%', 'max']]
    parts = [
        f"# Barrido del umbral de relevancia: {config['system']}",
        f"Partición `{config['partition']}`, {config['questions']} preguntas, k={config['k']}, dataset "
        f"`{config['dataset']}` (sha256 `{config['dataset_sha256'][:12]}`), versión `{config['version']}`.",
        f"**Umbral elegido: {label(config['best_threshold'])}** — criterio: {config['criterion']} "
        f"(tolerancia {config['tolerance']}). Puntaje por umbral: "
        + ', '.join(f'{t}: {v:.3f}' for t, v in config['scores'].items()) + '.',
        '## Similitud del primer chunk recuperado', markdown(top1.round(3)),
        '## Efecto de cada umbral (sin LLM)',
        'correct_rejection: fuera_de_dominio sin ningún chunk. false_rejection: preguntas del dominio sin ningún '
        'chunk. recall: de los chunks esperados, sobre los que pasan el umbral.',
        markdown(gating),
    ]
    if by_type is not None:
        parts += [
            '## Respuestas por umbral',
            '### Corrección media (correct=1, partial=0.5)', markdown(by_type['correctness'].unstack('tipo')),
            '### % correctas', markdown(by_type['correct'].unstack('tipo')),
            '### Tokens por umbral', markdown(pd.DataFrame(config['tokens']['by_threshold']).T.rename_axis('umbral')),
        ]
    return '\n\n'.join(parts) + '\n'


if __name__ == '__main__':
    setup_logging()
    main()
