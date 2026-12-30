"""Genera las preguntas de evaluación y arma evaluacion/dataset.json. Desde la raíz del repo:

    python -m evaluacion.generation.main                     # genera todos los tipos y arma el dataset
    python -m evaluacion.generation.main --dry-run           # muestra qué se generaría, sin llamar al LLM
    python -m evaluacion.generation.main --types single --n-single 40
    python -m evaluacion.generation.main --types typos       # solo rehace las variantes con errores (sin LLM)
    python -m evaluacion.generation.main --types informal    # solo rehace las variantes informales en español
    python -m evaluacion.generation.main --types title --n-title 15
    python -m evaluacion.generation.main --types plain --n-plain 20   # suma preguntas sin términos técnicos
    python -m evaluacion.generation.main --types manual      # solo rearma el dataset con las preguntas manuales

Tipos (--types):
    single        preguntas que se responden con un chunk (single_chunk)
    multi         preguntas que necesitan dos chunks relacionados (multi_chunk)
    title         preguntas escritas viendo solo el título del documento; los chunks que las responden
                  los marca otra llamada al LLM (single_chunk o multi_chunk, con 'origen': 'titulo')
    plain         preguntas que se responden con un chunk pero no usan términos técnicos ni nombres de la API
                  (single_chunk con 'origen': 'sin_terminos'); no tienen variantes
    distractors   preguntas fuera_de_dominio: otros lenguajes, web sin JavaScript, saludos, offtopic
    informal      variantes en español informal de chat (xq, q, tb...) de las preguntas base en español
    typos         variantes con errores ortográficos de las preguntas base
                  (informal y typos se rehacen solas cuando se regenera alguno de los tipos base)
    manual        no genera nada: rearma el dataset para sumar lo escrito a mano en --manual
                  (evaluacion/manual_questions.jsonl; ver evaluacion/generation/manual.py). Las preguntas
                  manuales entran siempre al dataset, con cualquier --types, y no tienen variantes.
                  Los ataques (tipo insegura) se escriben a mano en --insecure
                  (evaluacion/insecure_questions.jsonl), con el mismo formato, y entran igual.

Cada pregunta se genera en inglés, español y portugués (--languages), con la respuesta esperada en el
idioma de la pregunta. Las versiones de una misma pregunta comparten 'grupo' y partición.
"""
import argparse
import logging
import time
from pathlib import Path

from dotenv import load_dotenv

from backend.config import load_settings
from backend.llm.chat import create_chat
from backend.log import setup_logging
from backend.rag.chunking.versions import DEFAULT_CHUNKER, csv_path
from backend.rag.ingestion.dataset import read_chunks_csv
from evaluacion.generation.distractors import CATEGORIES, generate_distractors
from evaluacion.generation.files import merge, read_jsonl, write_jsonl
from evaluacion.generation.informal import informal_variants
from evaluacion.generation.manual import load_manual
from evaluacion.generation.plain_questions import generate_plain
from evaluacion.generation.questions import LANGUAGES, candidate_pairs, eligible, generate_multi, generate_single
from evaluacion.generation.title_questions import document_order, generate_from_titles
from evaluacion.generation.typos import typo_variants

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]

# Valor de --llm -> función que crea el modelo. Se crea al correr, después de cargar el .env.
LLMS = {
    'openai': lambda: create_chat(load_settings().question_generation_model, temperature=0.7),   # QUESTION_GENERATION_MODEL
}

# Tipo -> archivo JSONL en --generated. Las variantes (informal, typos) van al final porque parten de los demás.
FILES = {
    'single': 'single_chunk.jsonl',
    'multi': 'multi_chunk.jsonl',
    'title': 'title_questions.jsonl',
    'plain': 'plain_questions.jsonl',
    'distractors': 'distractors.jsonl',
    'informal': 'informal.jsonl',
    'typos': 'typos.jsonl',
}
BASE_TYPES = ['single', 'multi', 'title', 'distractors']  # los que se usan para hacer variantes
VARIANT_TYPES = {'informal', 'typos'}
LLM_TYPES = {'single', 'multi', 'title', 'plain', 'distractors', 'informal'}


def parse_args(argv=None):
    """Lee las opciones de la línea de comandos.

    Args:
        argv: lista de argumentos. Si es None, usa sys.argv.

    Returns:
        Las opciones leídas. La semilla y el dataset salen por defecto de la configuración (QUESTION_SEED,
        EVAL_DATASET).
    """
    settings = load_settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--types', nargs='+', choices=[*FILES, 'manual'], default=list(FILES))
    p.add_argument('--languages', nargs='+', choices=list(LANGUAGES), default=list(LANGUAGES),
                   help='idiomas de las preguntas; la respuesta esperada va en el idioma de la pregunta')
    p.add_argument('--n-single', type=int, default=20, help='preguntas por idioma (mínimo del TP: 20)')
    p.add_argument('--n-multi', type=int, default=10, help='preguntas por idioma (mínimo del TP: 10)')
    p.add_argument('--n-title', type=int, default=10, help='preguntas por idioma viendo solo el título (una por documento)')
    p.add_argument('--n-plain', type=int, default=20, help='preguntas por idioma sin términos técnicos (una por chunk)')
    p.add_argument('--title-max-chunks', type=int, default=4, help='descarta preguntas de título que necesitan más chunks')
    p.add_argument('--n-distractors', type=int, default=5, help='preguntas por categoría y por idioma')
    p.add_argument('--categories', nargs='+', choices=list(CATEGORIES), default=list(CATEGORIES),
                   help='categorías de distractoras')
    p.add_argument('--typo-variants', type=int, default=2, help='variantes con errores por pregunta')
    p.add_argument('--typo-rate', type=float, default=0.05, help='probabilidad de alterar cada letra')
    p.add_argument('--seed', type=int, default=settings.question_seed, help='por defecto: QUESTION_SEED')
    p.add_argument('--calibration-share', type=float, default=0.3, help='fracción de preguntas para calibración')
    p.add_argument('--min-tokens', type=int, default=50, help='chunks más cortos no se usan')
    p.add_argument('--max-tokens', type=int, default=2000, help='chunks más largos no se usan')
    p.add_argument('--csv', default=str(csv_path(DEFAULT_CHUNKER)), help='CSV de chunks (por defecto, el del chunking por defecto)')
    p.add_argument('--generated', default='evaluacion/generated', help='carpeta de los JSONL generados')
    p.add_argument('--manual', default='evaluacion/manual_questions.jsonl', help='preguntas escritas a mano')
    p.add_argument('--insecure', default='evaluacion/insecure_questions.jsonl',
                   help='preguntas insegura (ataques) escritas a mano')
    p.add_argument('--dataset', default=settings.eval_dataset, help='por defecto: EVAL_DATASET')
    p.add_argument('--llm', choices=list(LLMS), default='openai')
    p.add_argument('--dry-run', action='store_true', help='no llama al LLM ni escribe archivos')
    return p.parse_args(argv)


def base_questions(generated_dir) -> list[dict]:
    """Lee las preguntas ya generadas de los tipos que admiten variantes.

    Args:
        generated_dir: carpeta de los JSONL.

    Returns:
        Las preguntas de los archivos de BASE_TYPES que existen.
    """
    paths = [Path(generated_dir) / FILES[t] for t in BASE_TYPES]
    return [row for path in paths if path.exists() for row in read_jsonl(path)]


def dry_run(args, chunks, pool):
    """Muestra qué se generaría con cada tipo, sin llamar al LLM ni escribir archivos.

    Args:
        args: opciones del CLI.
        chunks: todos los chunks del CSV.
        pool: chunks aptos para generar preguntas.
    """
    if 'single' in args.types:
        sample = pool.sample(frac=1, random_state=args.seed).head(args.n_single)
        logger.info('(dry run) single_chunk usaría, como mínimo, estos chunks: %s', sample['id'].tolist())
    if 'multi' in args.types:
        pairs = [(a.id, b.id, rel) for (a, b, rel), _ in zip(candidate_pairs(pool, args.seed), range(args.n_multi))]
        logger.info('(dry run) multi_chunk usaría, como mínimo, estos pares: %s', pairs)
    if 'title' in args.types:
        docs = document_order(chunks, args.seed)['title'].head(args.n_title)
        logger.info('(dry run) title: preguntas a partir de los títulos, como mínimo: %s', docs.tolist())
    if 'plain' in args.types:
        sample = pool.sample(frac=1, random_state=args.seed + 1).head(args.n_plain)
        logger.info('(dry run) sin términos técnicos usaría, como mínimo, estos chunks: %s', sample['id'].tolist())
    if 'distractors' in args.types:
        logger.info('(dry run) distractoras: %d por categoría e idioma en %s', args.n_distractors, args.categories)
    if 'typos' in args.types:
        rows = base_questions(args.generated)
        logger.info('(dry run) typos: %d variantes de cada una de las %d preguntas ya generadas',
                    args.typo_variants, len(rows))
    if 'informal' in args.types:
        spanish = [r for r in base_questions(args.generated) if r.get('idioma') == 'es']
        logger.info('(dry run) informal: una variante de cada una de las %d preguntas base en español', len(spanish))


def main(argv=None):
    """Genera los tipos pedidos y arma el dataset.

    Args:
        argv: argumentos del CLI. Si es None, usa sys.argv.
    """
    load_dotenv(REPO_ROOT / '.env')
    args = parse_args(argv)
    chunks = read_chunks_csv(args.csv)
    pool = eligible(chunks, args.min_tokens, args.max_tokens)
    logger.info('%d chunks, %d aptos (%d a %d tokens)', len(chunks), len(pool), args.min_tokens, args.max_tokens)

    logger.info('idiomas: %s', args.languages)
    manual = load_manual(args.manual, chunks, args.calibration_share)   # se valida antes de gastar en el LLM
    insecure = load_manual(args.insecure, chunks, args.calibration_share)
    logger.info('%d preguntas manuales en %s y %d ataques en %s', len(manual), args.manual, len(insecure), args.insecure)
    manual += insecure
    if args.dry_run:
        dry_run(args, chunks, pool)
        return

    # las variantes dependen de las preguntas base: si se regenera alguna, se rehacen
    types = set(args.types) | (VARIANT_TYPES if set(BASE_TYPES) & set(args.types) else set())
    llm = LLMS[args.llm]() if LLM_TYPES & types else None
    started = time.perf_counter()
    generators = {
        'single': lambda: generate_single(pool, llm, args.n_single, args.seed, args.calibration_share, args.languages),
        'multi': lambda: generate_multi(pool, llm, args.n_multi, args.seed, args.calibration_share, args.languages),
        'title': lambda: generate_from_titles(chunks, llm, args.n_title, args.seed, args.calibration_share, args.languages,
                                               args.title_max_chunks),
        'plain': lambda: generate_plain(pool, llm, args.n_plain, args.seed, args.calibration_share, args.languages),
        'distractors': lambda: generate_distractors(llm, args.n_distractors, args.categories, args.calibration_share,
                                                    args.languages),
        'informal': lambda: informal_variants(base_questions(args.generated), llm),
        'typos': lambda: typo_variants(base_questions(args.generated), args.typo_variants, args.seed, args.typo_rate),
    }
    for kind in [t for t in FILES if t in types]:  # en el orden de FILES: variantes al final
        path = Path(args.generated) / FILES[kind]
        n = write_jsonl(path, generators[kind]())
        logger.info('%d preguntas (%s) escritas en %s', n, kind, path)

    counts = merge(args.generated, args.dataset, manual)
    logger.info('dataset escrito en %s: %s', args.dataset, counts)
    if llm is not None:
        logger.info('LLM %s: %d tokens según la API, %.1f s', llm.name, llm.tokens_used, time.perf_counter() - started)


if __name__ == '__main__':
    setup_logging()
    main()
