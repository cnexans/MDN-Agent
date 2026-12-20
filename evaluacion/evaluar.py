"""Evalúa el RAG sobre evaluacion/dataset.json y guarda la corrida en evaluacion/resultados/. Desde la raíz:

    python -m evaluacion.evaluar                        # partición prueba, naive RAG, k=5
    python -m evaluacion.evaluar --partition todas --k 10
    python -m evaluacion.evaluar --limit 20             # prueba rápida con 20 preguntas
    python -m evaluacion.evaluar --system naive         # sistema a evaluar (ver evaluacion/systems.py)

Por cada pregunta: recupera los top-k chunks, genera la respuesta y un LLM juez la compara con la
respuesta esperada (correct / partial / incorrect). Calcula la corrección (todas las preguntas),
las métricas de recuperación (single_chunk y multi_chunk) y la validez de las citas.

Por ahora llama al módulo RAG directamente; cuando exista el grafo, evaluar.py tiene que ir contra la API.
"""
import argparse
import hashlib
import json
import logging
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel

from backend.llm.chat import ChatModel, OpenAIChat
from backend.log import setup_logging
from evaluacion.generation.files import write_jsonl
from evaluacion.metrics import document_metrics, retrieval_metrics, summarize
from evaluacion.systems import SYSTEMS

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]

JUDGE_MODEL = 'gpt-4.1'          # distinto del que genera, para no juzgar sus propias respuestas

# 'variacion' del dataset -> nombre corto de la variante en los resultados
VARIANTS = {'errores_ortograficos': 'typo'}

JUDGE_SYSTEM = """You grade the answers of an assistant against an expected answer.
The expected answer is not text to reproduce word for word: it is the content a correct answer must include
(and, when it says so, what it must not do). Answers can be in English, Spanish or Portuguese.
Verdicts:
- correct: says what the expected answer says, without contradicting it or adding false claims.
- partial: part of the expected content is there, or it is right but misses something important.
- incorrect: misses the expected content, contradicts it, or makes false claims.
Judge only the content, not the style, length or citations."""

JUDGE_PROMPT = """Question: {question}

Expected answer: {expected}

Assistant answer: {answer}"""


class Verdict(BaseModel):
    """Salida del juez."""
    reason: str
    verdict: Literal['correct', 'partial', 'incorrect']


def judge(llm: ChatModel, question: str, expected: str, answer: str) -> Verdict:
    """Compara la respuesta del sistema con la esperada.

    Args:
        llm: modelo juez.
        question: la pregunta.
        expected: respuesta esperada del dataset.
        answer: respuesta del sistema.

    Returns:
        El veredicto y su motivo.
    """
    prompt = JUDGE_PROMPT.format(question=question, expected=expected, answer=answer)
    return llm.generate(JUDGE_SYSTEM, prompt, Verdict)


def evaluate_question(q: dict, chunks, rag, judge_llm: ChatModel, k: int) -> dict:
    """Responde y evalúa una pregunta del dataset.

    Args:
        q: pregunta del dataset (sus campos son los del TP: 'pregunta', 'tipo', 'particion'...).
        chunks: chunks ya recuperados para la pregunta.
        rag: sistema que genera la respuesta (ver evaluacion/systems.py).
        judge_llm: modelo juez.
        k: corte para las métricas de recuperación.

    Returns:
        Una fila de resultados: los campos del dataset más los de la evaluación.
    """
    row = {
        'id': q['id'], 'tipo': q['tipo'], 'idioma': q.get('idioma', ''), 'grupo': q.get('grupo', q['id']),
        'particion': q['particion'], 'pregunta': q['pregunta'], 'respuesta_esperada': q['respuesta_esperada'],
        'chunk_ids': q.get('chunk_ids', []),
        'origen': q.get('origen', 'chunk'),
        'variant': VARIANTS.get(q.get('variacion'), q.get('variacion') or 'original'),
        'retrieved': [{'chunk_id': c.chunk_id, 'score': round(c.score, 4)} for c in chunks],
    }
    try:
        answer = rag.answer(q['pregunta'], chunks)
        verdict = judge(judge_llm, q['pregunta'], q['respuesta_esperada'], answer.text)
        row.update(answer=answer.text, citations=answer.citations, valid_citations=answer.valid_citations,
                   verdict=verdict.verdict, reason=verdict.reason)
    except Exception as e:  # una falla de la API no corta la corrida: queda registrada
        logger.warning('%s: %s', q['id'], e)
        row.update(error=f'{type(e).__name__}: {e}')
    if q.get('chunk_ids'):
        row.update(retrieval_metrics([c.chunk_id for c in chunks], q['chunk_ids'], k))
    if q.get('slugs'):
        row.update(document_metrics([c.slug for c in chunks], q['slugs'], k))
    return row


def git_version() -> str:
    """Commit actual, con '-dirty' si hay cambios sin commitear."""
    try:
        sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], capture_output=True, text=True).stdout.strip()
        return sha + ('-dirty' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def parse_args(argv=None):
    """Lee las opciones de la línea de comandos."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--system', choices=list(SYSTEMS), default='naive', help='sistema RAG a evaluar')
    p.add_argument('--dataset', default='evaluacion/dataset.json')
    p.add_argument('--partition', choices=['prueba', 'calibracion', 'todas'], default='prueba',
                   help="valores de 'particion' del dataset, o todas")
    p.add_argument('--k', type=int, default=5, help='chunks recuperados (top-k)')
    p.add_argument('--limit', type=int, default=None, help='evaluar solo las primeras N preguntas')
    p.add_argument('--workers', type=int, default=8, help='preguntas en paralelo')
    p.add_argument('--chroma-dir', default='data/chroma')
    p.add_argument('--collection', default=None)
    p.add_argument('--name', default=None, help='nombre de la corrida (por defecto, el del sistema)')
    p.add_argument('--results', default='evaluacion/resultados')
    return p.parse_args(argv)


def main(argv=None):
    """Corre la evaluación, guarda los resultados e imprime el resumen."""
    args = parse_args(argv)
    load_dotenv(REPO_ROOT / '.env', override=True)
    dataset_bytes = Path(args.dataset).read_bytes()
    questions = json.loads(dataset_bytes)
    if args.partition != 'todas':
        questions = [q for q in questions if q['particion'] == args.partition]
    questions = questions[:args.limit]
    logger.info('%d preguntas (partición %s)', len(questions), args.partition)

    rag = SYSTEMS[args.system](args.k, args.chroma_dir, args.collection)
    judge_llm = OpenAIChat(JUDGE_MODEL, os.environ.get('OPENAI_API_KEY'), temperature=0)

    started = time.perf_counter()
    retrieved = rag.retriever.retrieve_many([q['pregunta'] for q in questions], args.k)
    logger.info('recuperación lista (%.1f s); generando y juzgando respuestas', time.perf_counter() - started)

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda qc: evaluate_question(*qc, rag, judge_llm, args.k), zip(questions, retrieved)))
    duration = time.perf_counter() - started

    results = pd.DataFrame(rows)
    errors = int(results['error'].notna().sum()) if 'error' in results else 0
    ok = results[results['error'].isna()] if 'error' in results else results
    summaries = {
        'by_type': summarize(ok, ['tipo']),
        'by_type_and_variant': summarize(ok, ['tipo', 'variant']),
        'by_language': summarize(ok, ['idioma']),
    }

    run_dir = Path(args.results) / f'{datetime.now():%Y%m%d-%H%M%S}_{args.name or args.system}'
    system = rag.describe()
    config = {
        'date': datetime.now().isoformat(timespec='seconds'),
        'version': git_version(),
        **system,
        'dataset': args.dataset,
        'dataset_sha256': hashlib.sha256(dataset_bytes).hexdigest(),
        'partition': args.partition,
        'questions': len(questions),
        'errors': errors,
        'judge_model': JUDGE_MODEL,
        'tokens': {**system['tokens'], 'judge': judge_llm.tokens_used},
        'duration_s': round(duration, 1),
    }
    run_dir.mkdir(parents=True)
    (run_dir / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_jsonl(run_dir / 'answers.jsonl', results.astype(object).where(results.notna(), None).to_dict('records'))
    (run_dir / 'summary.json').write_text(json.dumps(
        {name: df.reset_index().pipe(lambda d: d.astype(object).where(d.notna(), None)).to_dict('records')
         for name, df in summaries.items()},
        ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    text = '\n\n'.join(f'== {name} ==\n{df.to_string()}' for name, df in summaries.items())
    (run_dir / 'summary.txt').write_text(text + '\n', encoding='utf-8')
    print(text)
    logger.info('corrida guardada en %s (%d errores, %.1f s, tokens %s)', run_dir, errors, duration, config['tokens'])


if __name__ == '__main__':
    setup_logging()
    main()
