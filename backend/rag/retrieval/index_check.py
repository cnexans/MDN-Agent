"""Verificación de que el índice de Chroma corresponde al modelo de embeddings configurado (para GET /ready).

El índice queda atado al modelo con el que se ingestó: el nombre de la colección lo incluye
(default_collection_name) y su metadata lo guarda en 'embedding_model' (ver Ingestor.run). Si se cambia de
modelo sin re-ingestar, la búsqueda compararía vectores de dos modelos (o de dos dimensiones) distintos.
"""
from backend.rag.retrieval.index import read_only_client


def index_problem(persist_dir: str, collection_name: str, embedding_model: str, dimension: int) -> str | None:
    """Qué impide usar el índice con el modelo de embeddings configurado, o None si corresponde.

    Abre el índice con read_only_client (una copia de trabajo: no modifica la carpeta versionada).

    Args:
        persist_dir: carpeta de Chroma.
        collection_name: colección que usa la versión configurada.
        embedding_model: modelo de embeddings configurado, como lo guarda la metadata ('text-embedding-3-small').
        dimension: dimensión configurada de sus vectores.

    Returns:
        None si la colección existe, no está vacía, se ingestó con ese modelo y sus vectores tienen esa
        dimensión; si no, el motivo.
    """
    try:
        collection = read_only_client(persist_dir).get_collection(collection_name)
    except FileNotFoundError as e:
        return str(e)
    except Exception as e:     # Chroma: NotFoundError (o ValueError en otras versiones) si no existe
        return f'No se pudo abrir la colección {collection_name} en {persist_dir}: {e}'
    stored = (collection.metadata or {}).get('embedding_model')
    if stored != embedding_model:
        return (f'La colección {collection_name} se ingestó con el modelo {stored!r} y el configurado es '
                f'{embedding_model!r}: hay que re-ingestar')
    if collection.count() == 0:
        return f'La colección {collection_name} está vacía: hay que ingestar'
    embeddings = collection.get(limit=1, include=['embeddings'])['embeddings']
    stored_dimension = len(embeddings[0])
    if stored_dimension != dimension:
        return (f'Los vectores de la colección {collection_name} tienen dimensión {stored_dimension} y la '
                f'configurada es {dimension}: hay que re-ingestar')
    return None
