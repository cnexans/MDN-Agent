"""Carga los chunks (con sus embeddings y metadatos) en una colección de Chroma."""
import math
import re
import time

import chromadb
import pandas as pd
from chromadb.config import Settings

from backend.rag.chunking.versions import DEFAULT_CHUNKER
from backend.rag.embeddings import EmbeddingModel

METADATA_FIELDS = [
    'doc_id', 'chunk_id', 'heading', 'level', 'slug', 'title', 'short_title', 'page_type', 'sidebar',
    'file', 'n_chars', 'n_tokens', 'status', 'browser_compat', 'spec_urls',
    'edges', 'internal_links', 'external_links',
]
INT_FIELDS = {'chunk_id', 'n_chars', 'n_tokens'}


def chunk_metadata(row: dict) -> dict:
    """Arma los metadatos de Chroma de un chunk.

    Chroma solo acepta valores escalares: las listas ya vienen como JSON desde el CSV.

    Args:
        row: fila del CSV de chunks, como dict.

    Returns:
        Dict con los campos de METADATA_FIELDS que tienen valor. chunk_id, n_chars y n_tokens
        como int, el resto como str.
    """
    meta = {}
    for field in METADATA_FIELDS:
        value = row.get(field)
        if value is None or value == '' or (isinstance(value, float) and math.isnan(value)):
            continue
        meta[field] = int(value) if field in INT_FIELDS else str(value)
    return meta


def default_collection_name(model_name: str, chunker: str = DEFAULT_CHUNKER) -> str:
    """Nombre de la colección: 'mdn_<chunking>_<modelo>', con los caracteres no válidos como '_'.

    Args:
        model_name: nombre del modelo de embeddings.
        chunker: versión del chunking (ver backend/rag/chunking/versions.py).

    Returns:
        El nombre de la colección.
    """
    return re.sub(r'[^a-zA-Z0-9._-]', '_', f'mdn_{chunker}_{model_name}')


class Ingestor:
    """Embebe chunks y los carga en una colección de Chroma."""
    def __init__(self, embedding_model: EmbeddingModel, persist_dir: str, collection_name: str | None = None,
                 batch_size: int = 100, max_batch_tokens: int = 200_000, progress=None):
        """Configura la ingesta.

        Args:
            embedding_model: modelo que calcula los embeddings.
            persist_dir: carpeta de la base de Chroma.
            collection_name: nombre de la colección. Por defecto, default_collection_name del modelo.
            batch_size: máximo de chunks por pedido al modelo.
            max_batch_tokens: máximo de tokens por pedido al modelo.
            progress: función opcional que recibe (lote actual, total de lotes) después de cada lote.
        """
        self.model = embedding_model
        self.persist_dir = persist_dir
        self.collection_name = collection_name or default_collection_name(embedding_model.name)
        self.batch_size = batch_size
        self.max_batch_tokens = max_batch_tokens   # la API de OpenAI limita los tokens por pedido
        self.progress = progress

    def batches(self, chunks: pd.DataFrame):
        """Divide los chunks en lotes que respetan batch_size y max_batch_tokens.

        Un chunk que por sí solo supera max_batch_tokens va en un lote propio.

        Args:
            chunks: DataFrame con la columna 'n_tokens'.

        Yields:
            Porciones consecutivas del DataFrame.
        """
        start, tokens = 0, 0
        for i, n in enumerate(chunks['n_tokens']):
            if i > start and (i - start >= self.batch_size or tokens + n > self.max_batch_tokens):
                yield chunks.iloc[start:i]
                start, tokens = i, 0
            tokens += n
        if start < len(chunks):
            yield chunks.iloc[start:]

    def run(self, chunks: pd.DataFrame, dry_run: bool = False) -> dict:
        """Embebe los chunks y los guarda en Chroma con upsert: correrlo de nuevo no duplica.

        Los chunks con texto vacío se saltan.

        Args:
            chunks: DataFrame con las columnas del CSV de chunks.
            dry_run: si es True, solo calcula las estadísticas, sin llamar al modelo ni escribir en disco.

        Returns:
            Estadísticas de la ingesta. Sin dry run incluye además 'api_tokens_used' (tokens que
            informó la API), 'duration_s' (tiempo total), 'embedding_s' (tiempo esperando al
            modelo) y 'collection_count' (chunks de la colección al terminar).
        """
        empty = chunks['text'].str.strip() == ''
        to_embed = chunks[~empty]
        batches = list(self.batches(to_embed))

        stats = {
            'embedding_model': self.model.name,
            'collection': self.collection_name,
            'persist_dir': str(self.persist_dir),
            'chunks_to_embed': len(to_embed),
            'skipped_empty': int(empty.sum()),
            'tokens_to_embed': int(to_embed['n_tokens'].sum()),
            'batches': len(batches),
        }
        if dry_run:
            return stats

        started = time.perf_counter()
        tokens_before = self.model.tokens_used
        embedding_s = 0.0

        client = chromadb.PersistentClient(path=str(self.persist_dir), settings=Settings(anonymized_telemetry=False))
        collection = client.get_or_create_collection(
            self.collection_name,
            metadata={'hnsw:space': 'cosine', 'embedding_model': self.model.name},
            embedding_function=None,
        )
        for n, batch in enumerate(batches, start=1):
            texts = batch['text'].tolist()
            t0 = time.perf_counter()
            vectors = self.model.embed(texts)
            embedding_s += time.perf_counter() - t0
            if len(vectors) != len(texts):
                raise ValueError(f'El modelo devolvió {len(vectors)} embeddings para {len(texts)} textos')
            collection.upsert(
                ids=batch['id'].tolist(),
                embeddings=vectors,
                documents=texts,
                metadatas=[chunk_metadata(row) for row in batch.to_dict('records')],
            )
            if self.progress:
                self.progress(n, len(batches))

        stats['api_tokens_used'] = self.model.tokens_used - tokens_before
        stats['duration_s'] = round(time.perf_counter() - started, 1)
        stats['embedding_s'] = round(embedding_s, 1)
        stats['collection_count'] = collection.count()
        return stats
