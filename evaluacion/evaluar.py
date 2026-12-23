"""Evalúa una versión del RAG a través de la API sobre evaluacion/dataset.json y guarda la corrida en
evaluacion/resultados/. Con la API levantada (make api), desde la raíz:

    python -m evaluacion.evaluar                        # partición prueba, versión por defecto
    python -m evaluacion.evaluar --system v0_naive      # otra versión: POST /v0/predict
    python -m evaluacion.evaluar --limit 20             # prueba rápida con 20 preguntas
    python -m evaluacion.evaluar --api-url http://otro-host:8000
    python -m evaluacion.evaluar --judges openai:gpt-6.1-terra openai:gpt-6.1-sol bedrock:global.anthropic.claude-sonnet-4-6
    python -m evaluacion.evaluar --ragas openai:gpt-6.1-terra # suma las métricas de RAGAS
    python -m evaluacion.evaluar --system v2a_rewrite_luna --fraction 0.25 --baseline evaluacion/resultados/<corrida>

Modo fracción (--fraction): para estimar rápido si un cambio (otro modelo, otro prompt, otra versión) mejora,
sin correr todo el eval. Evalúa una fracción de los grupos de cada tipo (un grupo es una pregunta con sus
traducciones y variantes), elegidos por hash con --seed: siempre los mismos para la misma fracción y semilla,
así dos versiones se comparan en las mismas preguntas, y la fracción chica es parte de la grande. Con
--baseline <corrida> compara, en las preguntas que tienen las dos corridas, la correctness y el recall contra
los de esa corrida (por ejemplo, la última corrida completa de la versión actual), con la diferencia pareada e
IC bootstrap al 95% remuestreando grupos. Con pocas preguntas el IC es ancho: sirve para descartar o
priorizar cambios; el resultado que se informa es el de la corrida completa.

Por cada pregunta llama a POST /<vN>/predict con debug=true, igual que cualquier cliente: la versión responde
con su propia configuración (k, umbral, modelos) y el estado de debug trae los chunks recuperados, las citas,
los tokens de la generación y esa configuración. Un panel de LLM jueces compara la respuesta con la esperada
(correct / partial / incorrect). Calcula la correctness (todas las preguntas), las métricas de recuperación
(single_chunk y multi_chunk), la validez de las citas y, con --ragas, las métricas de RAGAS (ver
evaluacion/ragas_metrics.py).

La API key sale de EVAL_API_KEY (o, si no está, FRONTEND_API_KEY) en .env; tiene que estar en API_KEYS.
Los barridos (topk_sweep.py, threshold_sweep.py) no pasan por la API: arman la versión en el proceso para
variar k y umbral, y reusan el puntaje de acá (evaluate_question).

Los modelos se dan como "proveedor:modelo" (ver create_chat en backend/llm/chat.py). Con varios
jueces, el veredicto de la pregunta es la mediana de sus puntajes (correct=1, partial=0,5,
incorrect=0), redondeada hacia abajo si hay empate: dos jueces que no coinciden dan el más severo.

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
from typing import Callable, Literal

import httpx
import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel

from backend.llm.chat import ChatModel, create_chat
from backend.log import setup_logging
from backend.rag.versions import DEFAULT_VERSION, VERSIONS, prefix
from evaluacion.generation.files import read_jsonl, write_jsonl
from evaluacion.metrics import SCORES, bootstrap_ci, document_metrics, retrieval_metrics, summarize

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_JUDGES = ['openai:gpt-6.1-terra']  # distinto del que genera, para no juzgar sus propias respuestas
RAGAS_EMBEDDINGS = 'text-embedding-3-small'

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


def aggregate(verdicts: list[str]) -> str:
    """Veredicto del panel: la mediana de los puntajes, la más baja si hay empate entre dos.

    Args:
        verdicts: veredicto de cada juez que respondió.

    Returns:
        correct, partial o incorrect.
    """
    scores = sorted(SCORES[v] for v in verdicts)
    median = scores[(len(scores) - 1) // 2]
    return next(v for v, s in SCORES.items() if s == median)


def usage_snapshot(models: dict) -> dict:
    """Copia del consumo desglosado (input, cached, output, reasoning) de cada modelo, por nombre."""
    return {name: dict(getattr(m, 'usage', {}) or {}) for name, m in models.items()}


def usage_diff(after: dict, before: dict) -> dict:
    """Consumo entre dos usage_snapshot: lo que gastó cada modelo en ese tramo."""
    return {name: {key: n - before.get(name, {}).get(key, 0) for key, n in usage.items()}
            for name, usage in after.items()}


def prediction_from_answer(answer) -> dict:
    """Una respuesta del RAG (backend/rag) con la misma forma que predict_via_api."""
    return {
        'answer': answer.text, 'citations': answer.citations, 'valid_citations': answer.valid_citations,
        'chunks': [{'chunk_id': c.chunk_id, 'score': c.score, 'slug': c.slug, 'text': c.text} for c in answer.chunks],
        'usage': getattr(answer, 'usage', {}),
    }


def predict_via_api(client: httpx.Client, route: str, question: str) -> dict:
    """Pregunta a la API como cualquier cliente, con debug=true para recibir los chunks y la configuración.

    Args:
        client: cliente HTTP con la API key.
        route: prefijo de la versión, por ejemplo '/v1'.
        question: la pregunta.

    Returns:
        answer, citations, valid_citations, chunks (chunk_id, score, slug, text), usage, trace_id, latency_ms,
        config (la configuración de la versión que respondió, sin tokens) y, en las versiones con reescritura
        de la query, rewrite (queries con las que se buscó y sus tokens).
    """
    r = client.post(f'{route}/predict', json={'user': 'evaluacion', 'prompt': question, 'debug': True})
    r.raise_for_status()
    body = r.json()
    state = body['state']
    return {
        'answer': body['response'], 'trace_id': body['trace_id'],
        'citations': state['citations'], 'valid_citations': state['valid_citations'],
        'chunks': [{key: d.get(key) for key in ('chunk_id', 'score', 'slug', 'text')} for d in state['retrieved_docs']],
        'usage': state.get('usage') or {}, 'latency_ms': state.get('latency_ms'), 'config': state['config'],
        **({'rewrite': state['rewrite']} if state.get('rewrite') else {}),
    }


def score_question(q: dict, predict: Callable[[dict], dict], judges: list[ChatModel], k: int | None = None) -> dict:
    """Obtiene la respuesta a una pregunta del dataset y la evalúa.

    Args:
        q: pregunta del dataset (sus campos son los del TP: 'pregunta', 'tipo', 'particion'...).
        predict: devuelve la respuesta a la pregunta con la forma de predict_via_api.
        judges: panel de modelos jueces (uno o más).
        k: corte para las métricas de recuperación. Si es None, el k de la versión que respondió.

    Returns:
        Una fila de resultados: los campos del dataset más los de la evaluación. 'config' (de la API) y
        'contexts' (textos de los chunks, para RAGAS) los saca quien la guarda.
    """
    row = {
        'id': q['id'], 'tipo': q['tipo'], 'idioma': q.get('idioma', ''), 'grupo': q.get('grupo', q['id']),
        'particion': q['particion'], 'pregunta': q['pregunta'], 'respuesta_esperada': q['respuesta_esperada'],
        'chunk_ids': q.get('chunk_ids', []),
        'origen': q.get('origen', 'chunk'),
        'variant': VARIANTS.get(q.get('variacion'), q.get('variacion') or 'original'),
    }
    try:
        p = predict(q)
        chunks = p['chunks']
        k = k or (p.get('config') or {}).get('k') or len(chunks)
        row.update(retrieved=[{'chunk_id': c['chunk_id'], 'score': round(c['score'], 4)} for c in chunks],
                   answer=p['answer'], citations=p['citations'], valid_citations=p['valid_citations'],
                   contexts=[c['text'] for c in chunks], generation_usage=p.get('usage') or {},
                   **{key: p[key] for key in ('trace_id', 'latency_ms', 'config') if key in p})
        if 'rewrite' in p:
            row.update(queries=p['rewrite']['queries'], rewrite_usage=p['rewrite']['usage'])
        if q.get('chunk_ids'):
            row.update(retrieval_metrics([c['chunk_id'] for c in chunks], q['chunk_ids'], k))
        if q.get('slugs'):
            row.update(document_metrics([c['slug'] for c in chunks], q['slugs'], k))
        verdicts, reasons = {}, {}
        for llm in judges:
            try:
                v = judge(llm, q['pregunta'], q['respuesta_esperada'], p['answer'])
                verdicts[llm.spec], reasons[llm.spec] = v.verdict, v.reason
            except Exception as e:  # un juez que falla no anula a los demás
                logger.warning('%s juez %s: %s', q['id'], llm.spec, e)
                verdicts[llm.spec], reasons[llm.spec] = None, f'{type(e).__name__}: {e}'
        answered = [v for v in verdicts.values() if v]
        if not answered:
            raise RuntimeError('ningún juez respondió')
        row.update(verdict=aggregate(answered), verdicts=verdicts, reasons=reasons,
                   judge_agreement=len(set(answered)) == 1)
    except Exception as e:  # una falla de la API no corta la corrida: queda registrada
        logger.warning('%s: %s', q['id'], e)
        row.update(error=f'{type(e).__name__}: {e}')
    return row


def evaluate_question(q: dict, chunks, rag, judges: list[ChatModel], k: int) -> dict:
    """Para los barridos, que arman la versión en el proceso: responde con chunks ya recuperados y evalúa.

    Args:
        q: pregunta del dataset.
        chunks: chunks ya recuperados para la pregunta.
        rag: versión del RAG (ver backend/rag/versions.py).
        judges: panel de modelos jueces.
        k: corte para las métricas de recuperación.
    """
    return score_question(q, lambda q: prediction_from_answer(rag.answer(q['pregunta'], chunks)), judges, k)


def sample_fraction(questions: list[dict], fraction: float, seed: int = 0) -> list[dict]:
    """Fracción de las preguntas para el modo fracción: grupos enteros, la misma fracción en cada tipo.

    Args:
        questions: preguntas del dataset.
        fraction: fracción de los grupos de cada tipo (entre 0 y 1); al menos un grupo por tipo.
        seed: semilla del orden de los grupos.

    Returns:
        Las preguntas de los grupos elegidos, en el orden del dataset. Los grupos se ordenan por el hash de
        (semilla, grupo), así que la elección no depende de la versión evaluada y una fracción más chica
        es parte de una más grande.
    """
    groups = {}
    for q in questions:
        groups.setdefault(q['tipo'], set()).add(q.get('grupo', q['id']))
    chosen = set()
    for tipo, names in groups.items():
        ranked = sorted(names, key=lambda g: hashlib.sha256(f'{seed}:{g}'.encode()).hexdigest())
        chosen |= {(tipo, g) for g in ranked[:max(1, round(fraction * len(ranked)))]}
    return [q for q in questions if (q['tipo'], q.get('grupo', q['id'])) in chosen]


def compare_with_baseline(results: pd.DataFrame, baseline_dir: Path) -> pd.DataFrame:
    """Compara la corrida con otra en las preguntas que tienen las dos (diferencia pareada).

    Args:
        results: filas de la corrida (sin errores).
        baseline_dir: carpeta de la corrida de referencia (con answers.jsonl).

    Returns:
        Por tipo y en total ('todas'): n, correctness de la corrida y de la referencia, diferencia media e IC
        bootstrap al 95% (remuestreando grupos), y recall de las dos (vacío en los tipos sin chunks esperados).

    Raises:
        SystemExit: si la referencia no tiene ninguna de las preguntas.
    """
    base = pd.DataFrame(read_jsonl(baseline_dir / 'answers.jsonl'))
    if 'error' in base:
        base = base[base['error'].isna()]
    cols = [c for c in ('id', 'verdict', 'recall') if c in base]
    m = results.merge(base[cols].rename(columns={c: f'{c}_baseline' for c in cols if c != 'id'}), on='id')
    if m.empty:
        raise SystemExit(f'La corrida de referencia {baseline_dir} no tiene ninguna de estas preguntas')
    m['score'], m['score_baseline'] = m['verdict'].map(SCORES), m['verdict_baseline'].map(SCORES)
    rows = {}
    for name, d in [('todas', m), *m.groupby('tipo')]:
        diff = d['score'] - d['score_baseline']
        lo, hi = bootstrap_ci(diff.values, d['grupo'].values)
        rows[name] = {'n': len(d), 'correctness': d['score'].mean(), 'baseline_correctness': d['score_baseline'].mean(),
                      'diff': diff.mean(), 'ci_low': lo, 'ci_high': hi,
                      'recall': d['recall'].mean() if 'recall' in d else None,
                      'baseline_recall': d['recall_baseline'].mean() if 'recall_baseline' in d else None}
    return pd.DataFrame.from_dict(rows, orient='index').rename_axis('tipo').astype(float).round(3)


def api_client(url: str, api_key: str) -> httpx.Client:
    """Cliente HTTP de la API con la API key (los tests lo reemplazan por un TestClient)."""
    return httpx.Client(base_url=url, headers={'X-API-Key': api_key}, timeout=180)


def sum_usage(usages) -> dict:
    """Suma consumos desglosados (input, cached, output, reasoning)."""
    total = {}
    for usage in usages:
        for key, n in (usage or {}).items():
            total[key] = total.get(key, 0) + (n or 0)
    return total


def add_judge_columns(results: pd.DataFrame, specs: list[str]) -> pd.DataFrame:
    """Una columna 'judge:<spec>' con el puntaje de cada juez (para resumir la correctness por juez)."""
    if 'verdicts' not in results or len(specs) < 2:
        return results
    for spec in specs:
        results[f'judge:{spec}'] = results['verdicts'].map(lambda v: SCORES.get(v.get(spec)) if isinstance(v, dict) else None)
    return results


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
    p.add_argument('--system', choices=list(VERSIONS), default=DEFAULT_VERSION,
                   help='versión del RAG a evaluar: se llama a su ruta /<vN>/predict')
    p.add_argument('--api-url', default='http://localhost:8000', help='URL de la API')
    p.add_argument('--dataset', default='evaluacion/dataset.json')
    p.add_argument('--partition', choices=['prueba', 'calibracion', 'todas'], default='prueba',
                   help="valores de 'particion' del dataset, o todas")
    p.add_argument('--judges', nargs='+', default=DEFAULT_JUDGES, metavar='PROVEEDOR:MODELO',
                   help='panel de jueces, por ejemplo openai:gpt-6.1-terra bedrock:global.anthropic.claude-sonnet-4-6')
    p.add_argument('--ragas', default=None, metavar='PROVEEDOR:MODELO',
                   help='calcula las métricas de RAGAS con este juez (por ahora, solo openai)')
    p.add_argument('--limit', type=int, default=None, help='evaluar solo las primeras N preguntas')
    p.add_argument('--fraction', type=float, default=1.0,
                   help='modo fracción: evaluar esta fracción de los grupos de cada tipo (por ejemplo 0.25)')
    p.add_argument('--seed', type=int, default=0, help='semilla de los grupos del modo fracción')
    p.add_argument('--baseline', default=None, metavar='CORRIDA',
                   help='carpeta de otra corrida con la que comparar en las mismas preguntas')
    p.add_argument('--workers', type=int, default=8, help='preguntas en paralelo')
    p.add_argument('--name', default=None, help='nombre de la corrida (por defecto, el del sistema)')
    p.add_argument('--results', default='evaluacion/resultados')
    return p.parse_args(argv)


def main(argv=None):
    """Corre la evaluación, guarda los resultados e imprime el resumen."""
    args = parse_args(argv)
    if not 0 < args.fraction <= 1:
        raise SystemExit(f'--fraction debe estar entre 0 y 1 (se pasó {args.fraction})')
    load_dotenv(REPO_ROOT / '.env', override=True)
    dataset_bytes = Path(args.dataset).read_bytes()
    questions = json.loads(dataset_bytes)
    if args.partition != 'todas':
        questions = [q for q in questions if q['particion'] == args.partition]
    if args.fraction < 1:
        questions = sample_fraction(questions, args.fraction, args.seed)
    questions = questions[:args.limit]
    logger.info('%d preguntas (partición %s, fracción %s)', len(questions), args.partition, args.fraction)
    if args.baseline:
        baseline_judges = json.loads((Path(args.baseline) / 'config.json').read_text()).get('judges')
        if baseline_judges != args.judges:
            logger.warning('la referencia se juzgó con %s y esta corrida con %s: la comparación mezcla paneles',
                           baseline_judges, args.judges)

    api_key = os.environ.get('EVAL_API_KEY') or os.environ.get('FRONTEND_API_KEY')
    if not api_key:
        raise SystemExit('Falta EVAL_API_KEY (o FRONTEND_API_KEY) en .env: la API key con la que evaluar.py llama a la API')
    route = f'/{prefix(args.system)}'
    judges = [create_chat(spec, temperature=0) for spec in args.judges]

    started = time.perf_counter()
    with api_client(args.api_url, api_key) as client:
        try:
            client.get(f'{route}/health').raise_for_status()
        except httpx.HTTPError as e:
            raise SystemExit(f'La API no responde en {args.api_url}{route}/health ({e}). Levantala con make api.')
        logger.info('evaluando %s a través de %s%s/predict', args.system, args.api_url, route)
        with ThreadPoolExecutor(args.workers) as pool:
            rows = list(pool.map(lambda q: score_question(q, lambda q: predict_via_api(client, route, q['pregunta']),
                                                         judges), questions))
    configs = [row.pop('config') for row in rows if 'config' in row]
    if not configs:
        raise SystemExit('Ninguna pregunta tuvo respuesta de la API: ver los errores en el log')
    system = configs[0]

    ragas = None
    if args.ragas:
        from evaluacion.ragas_metrics import RagasScorer   # import pesado: solo si se pide
        ragas = RagasScorer(args.ragas, RAGAS_EMBEDDINGS, concurrency=args.workers)
        answered = [(q, row) for q, row in zip(questions, rows) if 'answer' in row]
        logger.info('RAGAS sobre %d respuestas con %s', len(answered), args.ragas)
        for (_, row), scores in zip(answered, ragas.score([(q, r['answer'], r['contexts']) for q, r in answered])):
            row.update(scores)
    for row in rows:
        row.pop('contexts', None)    # los textos ya están en Chroma; no se repiten en answers.jsonl
    duration = time.perf_counter() - started

    results = add_judge_columns(pd.DataFrame(rows), args.judges)
    errors = int(results['error'].notna().sum()) if 'error' in results else 0
    ok = results[results['error'].isna()] if 'error' in results else results
    summaries = {
        'by_type': summarize(ok, ['tipo']),
        'by_type_and_variant': summarize(ok, ['tipo', 'variant']),
        'by_origin': summarize(ok, ['tipo', 'origen']),
        'by_language': summarize(ok, ['idioma']),
    }
    if args.baseline:
        summaries['vs_baseline'] = compare_with_baseline(ok, Path(args.baseline))

    run_dir = Path(args.results) / f'{datetime.now():%Y%m%d-%H%M%S}_{args.name or args.system}'
    generation = sum_usage(row.get('generation_usage') for row in rows)
    rewrite = sum_usage(row.get('rewrite_usage') for row in rows)
    config = {
        'date': datetime.now().isoformat(timespec='seconds'),
        'version': git_version(),
        'api_url': args.api_url,
        'route': f'{route}/predict',
        **system,
        'dataset': args.dataset,
        'dataset_sha256': hashlib.sha256(dataset_bytes).hexdigest(),
        'partition': args.partition,
        'fraction': args.fraction,
        'seed': args.seed if args.fraction < 1 else None,
        'baseline': args.baseline,
        'questions': len(questions),
        'errors': errors,
        'judges': args.judges,
        'ragas': ragas.describe() if ragas else None,
        'usage': {'generation': generation, **({'rewrite': rewrite} if rewrite else {}),
                  **usage_snapshot({j.spec: j for j in judges})},
        'tokens': {'generation': generation.get('input', 0) + generation.get('output', 0),
                   **({'rewrite': rewrite.get('input', 0) + rewrite.get('output', 0)} if rewrite else {}),
                   'judges': {j.spec: j.tokens_used for j in judges},
                   **({'ragas': ragas.tokens_used} if ragas else {})},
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
