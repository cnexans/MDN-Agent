"""Genera el CSV de chunks y la base de Chroma. Se corre desde la raíz del repo:

    python -m backend.rag.ingestion.main                    # todos los pasos: chunk + ingest
    python -m backend.rag.ingestion.main --step chunk       # solo el CSV de chunks
    python -m backend.rag.ingestion.main --step ingest      # solo Chroma, a partir del CSV
    python -m backend.rag.ingestion.main --dry-run          # calcula y muestra métricas, sin escribir nada ni llamar a la API
    python -m backend.rag.ingestion.main --chunker v0_headings   # versión del chunking (backend/rag/chunking/versions.py)

Cada versión del chunking escribe su CSV en data/chunks/<versión>/chunks.csv y su colección mdn_<versión>_<modelo>.
Los valores por defecto del corpus (CORPUS_DIR), el chunking (CHUNKER), la carpeta de Chroma (CHROMA_DIR) y el
modelo de embeddings (EMBEDDING_MODEL) salen de la configuración (backend/config.py, .env.example).
"""
import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from backend.config import load_settings
from backend.log import setup_logging
from backend.rag.chunking.versions import CHUNKERS, csv_path
from backend.rag.embeddings import EmbeddingModel, OpenAIEmbeddings
from backend.rag.ingestion.dataset import add_token_counts, enrich_dataset, load_dataset, read_chunks_csv, to_csv_frame
from backend.rag.ingestion.ingestor import Ingestor, default_collection_name
from backend.rag.ingestion.metrics import chunk_metrics, format_metrics, tiktoken_counter

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]

# Corpus del TP: la JavaScript Guide de MDN (el valor por defecto del explorador del corpus; la ingesta usa CORPUS_DIR).
DEFAULT_PATTERN = './files/en-us/web/javascript/guide/**/*.md'

# Valor de --embedding-model -> función que crea el modelo. Se crea al correr, después de cargar el .env.
EMBEDDING_MODELS = {
    'openai': lambda: OpenAIEmbeddings(load_settings().embedding_model_name, os.environ.get('OPENAI_API_KEY')),
}


def corpus_pattern(corpus_dir: str) -> str:
    """El glob de los markdown de una carpeta del corpus, como lo espera load_dataset ('./files/.../**/*.md')."""
    return f'./{Path(corpus_dir).as_posix().strip("/")}/**/*.md'


def parse_args(argv=None):
    """Lee las opciones de la línea de comandos.

    Args:
        argv: lista de argumentos. Si es None, usa sys.argv.

    Returns:
        Las opciones leídas.

    Raises:
        ConfigError: si la configuración de las variables de entorno es inválida.
    """
    settings = load_settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--step', choices=['chunk', 'ingest', 'all'], default='all')
    p.add_argument('--dry-run', action='store_true', help='no escribe archivos ni llama al modelo de embeddings')
    p.add_argument('--pattern', default=corpus_pattern(settings.corpus_dir),
                   help="archivos del corpus (por defecto los de CORPUS_DIR, la JavaScript Guide; todo MDN: './files/**/*.md')")
    p.add_argument('--chunker', choices=list(CHUNKERS), default=settings.chunker, help='versión del chunking (CHUNKER)')
    p.add_argument('--csv', default=None, help='por defecto: data/chunks/<chunker>/chunks.csv')
    p.add_argument('--chroma-dir', default=settings.chroma_dir, help='por defecto: CHROMA_DIR')
    p.add_argument('--collection', default=None, help='por defecto: mdn_<chunker>_<modelo>')
    p.add_argument('--embedding-model', choices=list(EMBEDDING_MODELS), default='openai')
    p.add_argument('--batch-size', type=int, default=100)
    args = p.parse_args(argv)
    args.csv = args.csv or str(csv_path(args.chunker))
    return args


def run_chunk(args, count_tokens, max_input_tokens):
    """Paso chunk: carga el corpus, lo parte en chunks y escribe el CSV.

    Args:
        args: opciones del CLI.
        count_tokens: función que cuenta los tokens de una lista de textos.
        max_input_tokens: límite de tokens del modelo, solo para la métrica chunks_over_token_limit.

    Returns:
        DataFrame con las columnas del CSV. Con --dry-run no escribe el archivo.
    """
    chunks = (
        load_dataset(args.pattern)
        .pipe(enrich_dataset)
        .pipe(CHUNKERS[args.chunker])
        .pipe(add_token_counts, count_tokens)
        .pipe(to_csv_frame)
    )
    logger.info('%s', format_metrics('chunks', chunk_metrics(chunks, max_input_tokens)))
    if args.dry_run:
        logger.info('(dry run) no se escribió %s', args.csv)
    else:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        chunks.to_csv(args.csv, index=False, encoding='utf-8')
        logger.info('CSV escrito en %s', args.csv)
    return chunks


def run_ingest(args, chunks, embedding_model: EmbeddingModel):
    """Paso ingest: embebe los chunks y los carga en Chroma.

    Args:
        args: opciones del CLI.
        chunks: DataFrame con las columnas del CSV.
        embedding_model: modelo de embeddings a usar.

    Returns:
        Estadísticas de Ingestor.run.
    """
    def progress(n, total):
        """Registra el avance cada 50 lotes y en el último."""
        if n % 50 == 0 or n == total:
            logger.info('lote %d/%d', n, total)

    collection = args.collection or default_collection_name(embedding_model.name, args.chunker)
    ingestor = Ingestor(embedding_model, args.chroma_dir, collection, batch_size=args.batch_size,
                        progress=progress)
    stats = ingestor.run(chunks, dry_run=args.dry_run)
    logger.info('%s', format_metrics('ingest' + (' (dry run)' if args.dry_run else ''), stats))
    return stats


def main(argv=None, count_tokens=None):
    """Corre los pasos pedidos en la línea de comandos.

    Args:
        argv: argumentos del CLI. Si es None, usa sys.argv.
        count_tokens: contador de tokens. Por defecto, tiktoken con cl100k_base.
    """
    load_dotenv(REPO_ROOT / '.env')
    args = parse_args(argv)
    embedding_model = EMBEDDING_MODELS[args.embedding_model]()

    if args.step in ('chunk', 'all'):
        chunks = run_chunk(args, count_tokens or tiktoken_counter(), embedding_model.max_input_tokens)
    else:
        if not Path(args.csv).exists():
            logger.error('No existe %s: corré antes --step chunk (sin --dry-run)', args.csv)
            sys.exit(1)
        chunks = read_chunks_csv(args.csv)
        logger.info('%s', format_metrics('chunks (desde CSV)', chunk_metrics(chunks, embedding_model.max_input_tokens)))

    if args.step in ('ingest', 'all'):
        run_ingest(args, chunks, embedding_model)


if __name__ == '__main__':
    setup_logging()
    main()
