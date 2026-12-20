"""Evalúa el RAG sobre evaluacion/dataset.json y guarda la corrida en evaluacion/resultados/. Desde la raíz:

    python -m evaluacion.evaluar                        # partición prueba, naive RAG, k=5
    python -m evaluacion.evaluar --particion todas --k 10
    python -m evaluacion.evaluar --limit 20             # prueba rápida con 20 preguntas

Por cada pregunta: recupera los top-k chunks, genera la respuesta y un LLM juez la compara con la
respuesta esperada (correcta / parcial / incorrecta). Calcula la corrección (todas las preguntas),
las métricas de recuperación (single_chunk y multi_chunk) y la validez de las citas.

Por ahora llama al módulo RAG directamente; cuando exista la API, evaluar.py tiene que ir contra ella.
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
from backend.rag.embeddings import OpenAIEmbeddings
from backend.rag.naive import NaiveRAG
from backend.rag.retriever import DenseRetriever
from evaluacion.generacion.archivos import write_jsonl
from evaluacion.metricas import retrieval_metrics, summarize

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]

GENERATION_MODEL = 'gpt-4.1-mini'
JUDGE_MODEL = 'gpt-4.1'          # distinto del que genera, para no juzgar sus propias respuestas
EMBEDDING_MODEL = 'text-embedding-3-small'

JUDGE_SYSTEM = """You grade the answers of an assistant against an expected answer.
The expected answer is not text to reproduce word for word: it is the content a correct answer must include
(and, when it says so, what it must not do). Answers can be in English, Spanish or Portuguese.
Verdicts:
- correcta: says what the expected answer says, without contradicting it or adding false claims.
- parcial: part of the expected content is there, or it is right but misses something important.
- incorrecta: misses the expected content, contradicts it, or makes false claims.
Judge only the content, not the style, length or citations."""

JUDGE_PROMPT = """Question: {pregunta}

Expected answer: {esperada}

Assistant answer: {respuesta}"""


class Verdict(BaseModel):
    """Salida del juez."""
    motivo: str
    veredicto: Literal['correcta', 'parcial', 'incorrecta']


def judge(llm: ChatModel, pregunta: str, esperada: str, respuesta: str) -> Verdict:
    """Compara la respuesta del sistema con la esperada.

    Args:
        llm: modelo juez.
        pregunta: la pregunta.
        esperada: respuesta esperada del dataset.
        respuesta: respuesta del sistema.

    Returns:
        El veredicto y su motivo.
    """
    prompt = JUDGE_PROMPT.format(pregunta=pregunta, esperada=esperada, respuesta=respuesta)
    return llm.generate(JUDGE_SYSTEM, prompt, Verdict)


def evaluate_question(q: dict, chunks, rag: NaiveRAG, juez: ChatModel, k: int) -> dict:
    """Responde y evalúa una pregunta del dataset.

    Args:
        q: pregunta del dataset.
        chunks: chunks ya recuperados para la pregunta.
        rag: pipeline que genera la respuesta.
        juez: modelo juez.
        k: corte para las métricas de recuperación.

    Returns:
        Una fila de resultados.
    """
    row = {
        'id': q['id'], 'tipo': q['tipo'], 'idioma': q.get('idioma', ''), 'grupo': q.get('grupo', q['id']),
        'particion': q['particion'], 'variante': 'typo' if q.get('variacion_de') else 'original',
        'pregunta': q['pregunta'], 'respuesta_esperada': q['respuesta_esperada'],
        'chunk_ids': q.get('chunk_ids', []),
        'recuperados': [{'chunk_id': c.chunk_id, 'score': round(c.score, 4)} for c in chunks],
    }
    try:
        resp = rag.responder(q['pregunta'], chunks)
        verdict = judge(juez, q['pregunta'], q['respuesta_esperada'], resp.respuesta)
        row.update(respuesta=resp.respuesta, citas=resp.citas, citas_validas=resp.citas_validas,
                   veredicto=verdict.veredicto, motivo=verdict.motivo)
    except Exception as e:  # una falla de la API no corta la corrida: queda registrada
        logger.warning('%s: %s', q['id'], e)
        row.update(error=f'{type(e).__name__}: {e}')
    if q.get('chunk_ids'):
        row.update(retrieval_metrics([c.chunk_id for c in chunks], q['chunk_ids'], k))
    return row


def git_version() -> str:
    """Commit actual, con '-dirty' si hay cambios sin commitear."""
    try:
        sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], capture_output=True, text=True).stdout.strip()
        return sha + ('-dirty' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return 'desconocida'


def parse_args(argv=None):
    """Lee las opciones de la línea de comandos."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', default='evaluacion/dataset.json')
    p.add_argument('--particion', choices=['prueba', 'calibracion', 'todas'], default='prueba')
    p.add_argument('--k', type=int, default=5, help='chunks recuperados (top-k)')
    p.add_argument('--limit', type=int, default=None, help='evaluar solo las primeras N preguntas')
    p.add_argument('--workers', type=int, default=8, help='preguntas en paralelo')
    p.add_argument('--chroma-dir', default='data/chroma')
    p.add_argument('--collection', default=None)
    p.add_argument('--nombre', default='naive', help='nombre de la corrida, va en el nombre de la carpeta')
    p.add_argument('--resultados', default='evaluacion/resultados')
    return p.parse_args(argv)


def main(argv=None):
    """Corre la evaluación, guarda los resultados e imprime el resumen."""
    args = parse_args(argv)
    load_dotenv(REPO_ROOT / '.env', override=True)
    dataset_bytes = Path(args.dataset).read_bytes()
    questions = json.loads(dataset_bytes)
    if args.particion != 'todas':
        questions = [q for q in questions if q['particion'] == args.particion]
    questions = questions[:args.limit]
    logger.info('%d preguntas (partición %s)', len(questions), args.particion)

    api_key = os.environ.get('OPENAI_API_KEY')
    embeddings = OpenAIEmbeddings(EMBEDDING_MODEL, api_key)
    retriever = DenseRetriever(embeddings, args.chroma_dir, args.collection, args.k)
    rag = NaiveRAG(retriever, OpenAIChat(GENERATION_MODEL, api_key, temperature=0), args.k)
    juez = OpenAIChat(JUDGE_MODEL, api_key, temperature=0)

    started = time.perf_counter()
    vectors = [v for i in range(0, len(questions), 100)
               for v in embeddings.embed([q['pregunta'] for q in questions[i:i + 100]])]
    retrieved = retriever.recuperar_por_embeddings(vectors, args.k)
    logger.info('recuperación lista (%.1f s); generando y juzgando respuestas', time.perf_counter() - started)

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda qc: evaluate_question(*qc, rag, juez, args.k), zip(questions, retrieved)))
    duration = time.perf_counter() - started

    results = pd.DataFrame(rows)
    errors = int(results['error'].notna().sum()) if 'error' in results else 0
    ok = results[results['error'].isna()] if 'error' in results else results
    summaries = {
        'por_tipo': summarize(ok, ['tipo']),
        'por_tipo_y_variante': summarize(ok, ['tipo', 'variante']),
        'por_idioma': summarize(ok, ['idioma']),
    }

    run_dir = Path(args.resultados) / f'{datetime.now():%Y%m%d-%H%M%S}_{args.nombre}'
    config = {
        'fecha': datetime.now().isoformat(timespec='seconds'),
        'version': git_version(),
        'sistema': 'naive_rag',
        'dataset': args.dataset,
        'dataset_sha256': hashlib.sha256(dataset_bytes).hexdigest(),
        'particion': args.particion,
        'preguntas': len(questions),
        'errores': errors,
        'k': args.k,
        'modelo_embeddings': EMBEDDING_MODEL,
        'modelo_generacion': GENERATION_MODEL,
        'temperatura_generacion': 0,
        'modelo_juez': JUDGE_MODEL,
        'coleccion': retriever.collection_name,
        'tokens': {'embeddings': embeddings.tokens_used, 'generacion': rag.llm.tokens_used, 'juez': juez.tokens_used},
        'duracion_s': round(duration, 1),
    }
    run_dir.mkdir(parents=True)
    (run_dir / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_jsonl(run_dir / 'respuestas.jsonl', results.astype(object).where(results.notna(), None).to_dict('records'))
    (run_dir / 'resumen.json').write_text(json.dumps(
        {name: df.reset_index().pipe(lambda d: d.astype(object).where(d.notna(), None)).to_dict('records')
         for name, df in summaries.items()},
        ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    text = '\n\n'.join(f'== {name} ==\n{df.to_string()}' for name, df in summaries.items())
    (run_dir / 'resumen.txt').write_text(text + '\n', encoding='utf-8')
    print(text)
    logger.info('corrida guardada en %s (%d errores, %.1f s, tokens %s)', run_dir, errors, duration, config['tokens'])


if __name__ == '__main__':
    setup_logging()
    main()
