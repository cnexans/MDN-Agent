"""Genera las preguntas de evaluación y arma evaluacion/dataset.json. Desde la raíz del repo:

    python -m evaluacion.generacion.main                     # genera todos los tipos y arma el dataset
    python -m evaluacion.generacion.main --dry-run           # muestra qué se generaría, sin llamar al LLM
    python -m evaluacion.generacion.main --tipos single --n-single 40
    python -m evaluacion.generacion.main --tipos typos       # solo rehace las variantes con errores (sin LLM)

Tipos:
    single        preguntas que se responden con un chunk (single_chunk)
    multi         preguntas que necesitan dos chunks relacionados (multi_chunk)
    distractoras  preguntas fuera_de_dominio: otros lenguajes, web sin JavaScript, saludos, offtopic
    typos         variantes con errores ortográficos de las preguntas ya generadas de los otros tipos
                  (se rehacen solas cuando se regenera alguno de los otros tipos)

Cada pregunta se genera en inglés, español y portugués (--idiomas), con la respuesta esperada en el
idioma de la pregunta. Las versiones de una misma pregunta comparten 'grupo' y partición.
"""
import argparse
import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from backend.llm.chat import OpenAIChat
from backend.log import setup_logging
from backend.rag.dataset import read_chunks_csv
from evaluacion.generacion.archivos import read_jsonl, unir, write_jsonl
from evaluacion.generacion.distractoras import CATEGORIAS, generate_distractors
from evaluacion.generacion.preguntas import IDIOMAS, candidate_pairs, eligible, generate_multi, generate_single
from evaluacion.generacion.typos import typo_variants

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]

# Valor de --llm -> función que crea el modelo. Se crea al correr, después de cargar el .env.
LLMS = {
    'openai': lambda: OpenAIChat('gpt-4.1-mini', os.environ.get('OPENAI_API_KEY')),
}

# Tipo -> archivo JSONL en --generado. typos va último porque parte de los demás.
FILES = {
    'single': 'single_chunk.jsonl',
    'multi': 'multi_chunk.jsonl',
    'distractoras': 'distractoras.jsonl',
    'typos': 'typos.jsonl',
}
BASE_TYPES = ['single', 'multi', 'distractoras']  # los que se usan para hacer variantes con errores
LLM_TYPES = {'single', 'multi', 'distractoras'}


def parse_args(argv=None):
    """Lee las opciones de la línea de comandos.

    Args:
        argv: lista de argumentos. Si es None, usa sys.argv.

    Returns:
        Las opciones leídas.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tipos', nargs='+', choices=list(FILES), default=list(FILES))
    p.add_argument('--idiomas', nargs='+', choices=list(IDIOMAS), default=list(IDIOMAS),
                   help='idiomas de las preguntas; la respuesta esperada va en el idioma de la pregunta')
    p.add_argument('--n-single', type=int, default=20, help='preguntas por idioma (mínimo del TP: 20)')
    p.add_argument('--n-multi', type=int, default=10, help='preguntas por idioma (mínimo del TP: 10)')
    p.add_argument('--n-distractoras', type=int, default=5, help='preguntas por categoría y por idioma')
    p.add_argument('--categorias', nargs='+', choices=list(CATEGORIAS), default=list(CATEGORIAS),
                   help='categorías de distractoras')
    p.add_argument('--variantes-typo', type=int, default=2, help='variantes con errores por pregunta')
    p.add_argument('--tasa-typo', type=float, default=0.05, help='probabilidad de alterar cada letra')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--calibracion', type=float, default=0.3, help='fracción de preguntas para calibración')
    p.add_argument('--min-tokens', type=int, default=50, help='chunks más cortos no se usan')
    p.add_argument('--max-tokens', type=int, default=2000, help='chunks más largos no se usan')
    p.add_argument('--csv', default='data/chunks/chunks.csv')
    p.add_argument('--generado', default='evaluacion/generado', help='carpeta de los JSONL generados')
    p.add_argument('--fijas', default='evaluacion/fijas.json', help='preguntas escritas a mano')
    p.add_argument('--dataset', default='evaluacion/dataset.json')
    p.add_argument('--llm', choices=list(LLMS), default='openai')
    p.add_argument('--dry-run', action='store_true', help='no llama al LLM ni escribe archivos')
    return p.parse_args(argv)


def base_questions(generado) -> list[dict]:
    """Lee las preguntas ya generadas de los tipos que admiten variantes con errores.

    Args:
        generado: carpeta de los JSONL.

    Returns:
        Las preguntas de los archivos de BASE_TYPES que existen.
    """
    paths = [Path(generado) / FILES[tipo] for tipo in BASE_TYPES]
    return [row for path in paths if path.exists() for row in read_jsonl(path)]


def dry_run(args, pool):
    """Muestra qué se generaría con cada tipo, sin llamar al LLM ni escribir archivos.

    Args:
        args: opciones del CLI.
        pool: chunks aptos para generar preguntas.
    """
    if 'single' in args.tipos:
        sample = pool.sample(frac=1, random_state=args.seed).head(args.n_single)
        logger.info('(dry run) single_chunk usaría, como mínimo, estos chunks: %s', sample['id'].tolist())
    if 'multi' in args.tipos:
        pairs = [(a.id, b.id, rel) for (a, b, rel), _ in zip(candidate_pairs(pool, args.seed), range(args.n_multi))]
        logger.info('(dry run) multi_chunk usaría, como mínimo, estos pares: %s', pairs)
    if 'distractoras' in args.tipos:
        logger.info('(dry run) distractoras: %d por categoría e idioma en %s', args.n_distractoras, args.categorias)
    if 'typos' in args.tipos:
        rows = base_questions(args.generado)
        logger.info('(dry run) typos: %d variantes de cada una de las %d preguntas ya generadas',
                    args.variantes_typo, len(rows))


def main(argv=None):
    """Genera los tipos pedidos y arma el dataset.

    Args:
        argv: argumentos del CLI. Si es None, usa sys.argv.
    """
    args = parse_args(argv)
    load_dotenv(REPO_ROOT / '.env', override=True)
    chunks = read_chunks_csv(args.csv)
    pool = eligible(chunks, args.min_tokens, args.max_tokens)
    logger.info('%d chunks, %d aptos (%d a %d tokens)', len(chunks), len(pool), args.min_tokens, args.max_tokens)

    logger.info('idiomas: %s', args.idiomas)
    if args.dry_run:
        dry_run(args, pool)
        return

    llm = LLMS[args.llm]() if LLM_TYPES & set(args.tipos) else None
    started = time.perf_counter()
    generators = {
        'single': lambda: generate_single(pool, llm, args.n_single, args.seed, args.calibracion, args.idiomas),
        'multi': lambda: generate_multi(pool, llm, args.n_multi, args.seed, args.calibracion, args.idiomas),
        'distractoras': lambda: generate_distractors(llm, args.n_distractoras, args.categorias, args.calibracion,
                                                     args.idiomas),
        'typos': lambda: typo_variants(base_questions(args.generado), args.variantes_typo, args.seed, args.tasa_typo),
    }
    # las variantes dependen de las preguntas base: si se regenera alguna, se rehacen (no usan el LLM)
    tipos = set(args.tipos) | ({'typos'} if set(BASE_TYPES) & set(args.tipos) else set())
    for tipo in [t for t in FILES if t in tipos]:  # en el orden de FILES: typos al final
        path = Path(args.generado) / FILES[tipo]
        n = write_jsonl(path, generators[tipo]())
        logger.info('%d preguntas (%s) escritas en %s', n, tipo, path)

    counts = unir(args.generado, args.fijas, args.dataset)
    logger.info('dataset escrito en %s: %s', args.dataset, counts)
    if llm is not None:
        logger.info('LLM %s: %d tokens según la API, %.1f s', llm.name, llm.tokens_used, time.perf_counter() - started)


if __name__ == '__main__':
    setup_logging()
    main()
