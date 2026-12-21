"""Recuperación densa sobre la colección de Chroma que arma el Ingestor.

Implementa la interfaz del TP (recuperar(query) -> list[Chunk]) como retrieve(query).
"""
from dataclasses import dataclass, field

import chromadb
from chromadb.config import Settings

from backend.rag.embeddings import EmbeddingModel
from backend.rag.ingestion.ingestor import default_collection_name


@dataclass
class Chunk:
    """Un chunk recuperado, con lo necesario para citarlo.

    Attributes:
        chunk_id: id del chunk en el CSV de chunks (por ejemplo 'web/javascript/guide/closures#003').
        text: texto del chunk.
        score: similitud coseno con la query (1 es idéntico).
        doc_id: documento al que pertenece.
        title: título del documento.
        heading: título de la sección ('' en la introducción).
        slug: slug de MDN, para armar el link.
        metadata: el resto de la metadata guardada en Chroma.
    """
    chunk_id: str
    text: str
    score: float
    doc_id: str = ''
    title: str = ''
    heading: str = ''
    slug: str = ''
    metadata: dict = field(default_factory=dict, repr=False)

    @property
    def url(self) -> str:
        """Link a la página de MDN."""
        return f'https://developer.mozilla.org/en-US/docs/{self.slug}' if self.slug else ''


class DenseRetriever:
    """Búsqueda por similitud de embeddings en Chroma."""

    def __init__(self, embedding_model: EmbeddingModel, persist_dir: str = 'data/chroma',
                 collection_name: str | None = None, k: int = 5):
        """Prepara el recuperador sin abrir todavía la base.

        Args:
            embedding_model: el mismo modelo con el que se ingestó la colección.
            persist_dir: carpeta de Chroma.
            collection_name: colección. Si es None, la del chunking por defecto para ese modelo.
            k: cantidad de chunks a devolver por defecto.
        """
        self.model = embedding_model
        self.persist_dir = persist_dir
        self.collection_name = collection_name or default_collection_name(embedding_model.name)
        self.k = k
        self._collection = None

    @property
    def collection(self):
        """Colección de Chroma, abierta en el primer uso."""
        if self._collection is None:
            client = chromadb.PersistentClient(path=str(self.persist_dir), settings=Settings(anonymized_telemetry=False))
            self._collection = client.get_collection(self.collection_name)
        return self._collection

    def retrieve(self, query: str, k: int | None = None) -> list[Chunk]:
        """Devuelve los k chunks más parecidos a la query.

        Args:
            query: pregunta del usuario.
            k: cantidad de chunks. Si es None, usa self.k.

        Returns:
            Chunks ordenados de mayor a menor similitud.
        """
        return self.retrieve_by_embeddings(self.model.embed([query]), k)[0]

    def retrieve_many(self, queries: list[str], k: int | None = None, batch_size: int = 100) -> list[list[Chunk]]:
        """Recupera para varias queries: las embebe en lotes y consulta Chroma una vez por lote.

        Args:
            queries: preguntas.
            k: cantidad de chunks por query. Si es None, usa self.k.
            batch_size: queries por llamada al modelo de embeddings.

        Returns:
            Una lista de chunks por query, en el mismo orden.
        """
        results = []
        for i in range(0, len(queries), batch_size):
            results += self.retrieve_by_embeddings(self.model.embed(queries[i:i + batch_size]), k)
        return results

    def retrieve_by_embeddings(self, embeddings: list[list[float]], k: int | None = None) -> list[list[Chunk]]:
        """Como retrieve, pero con queries ya embebidas y en lote (lo usa la evaluación).

        Args:
            embeddings: un vector por query.
            k: cantidad de chunks por query. Si es None, usa self.k.

        Returns:
            Una lista de chunks por query.
        """
        res = self.collection.query(query_embeddings=embeddings, n_results=k or self.k,
                                    include=['documents', 'metadatas', 'distances'])
        return [
            [to_chunk(cid, doc, meta, dist) for cid, doc, meta, dist in zip(ids, docs, metas, dists)]
            for ids, docs, metas, dists in zip(res['ids'], res['documents'], res['metadatas'], res['distances'])
        ]


def to_chunk(chunk_id: str, text: str, metadata: dict, distance: float) -> Chunk:
    """Arma un Chunk a partir de un resultado de Chroma (distancia coseno -> similitud)."""
    metadata = metadata or {}
    return Chunk(
        chunk_id=chunk_id, text=text, score=1 - distance,
        doc_id=metadata.get('doc_id', ''), title=metadata.get('title', ''),
        heading=metadata.get('heading', ''), slug=metadata.get('slug', ''), metadata=metadata,
    )


def filter_by_score(chunks: list[Chunk], min_score: float | None) -> list[Chunk]:
    """Descarta los chunks con similitud menor a min_score (umbral de relevancia).

    Args:
        chunks: chunks recuperados, en orden.
        min_score: umbral de similitud coseno. None o 0 no filtra.

    Returns:
        Los chunks que pasan el umbral, en el mismo orden (puede quedar vacía).
    """
    return [c for c in chunks if not min_score or c.score >= min_score]
