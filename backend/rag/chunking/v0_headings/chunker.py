"""v0_headings: un chunk por sección, cortando en los encabezados h2 y h3.

Cada chunk empieza con el texto de su título; la introducción (antes del primer título) es un chunk
sin título. Las secciones sin contenido además del título se descartan.
"""
import pandas as pd
from bs4 import BeautifulSoup, Tag
from markdown import markdown

from backend.rag.ingestion.dataset import clean_content

TAGS = ['h2', 'h3']


def chunks_by_tags(md: str, tags: list):
    """Parte un documento en secciones según sus encabezados.

    Cada sección empieza con el texto de su título y llega hasta el próximo título de cualquiera
    de los tags.

    Args:
        md: texto markdown.
        tags: encabezados HTML que abren una sección nueva, por ejemplo ['h2', 'h3'].

    Returns:
        Lista de dicts {'heading', 'level', 'text'}. La primera sección es la introducción
        (heading y level en None). Se descartan las secciones vacías: las que no tienen
        contenido además del título.
    """
    html = markdown(md, extensions=["fenced_code", "tables"])
    soup = BeautifulSoup(html, "html.parser")
    # intro antes del primer título
    sections = [{"heading": None, "level": None, "text": "", "has_content": False}]
    for el in soup.children:
        if not isinstance(el, Tag):
            continue
        if el.name in tags:
            heading = el.get_text(strip=True)
            sections.append({"heading": heading, "level": el.name, "text": heading + "\n", "has_content": False})
        else:
            text = el.get_text("\n") + "\n"
            sections[-1]["text"] += text
            sections[-1]["has_content"] = sections[-1]["has_content"] or bool(text.strip())
    return [{k: s[k] for k in ("heading", "level", "text")} for s in sections if s["has_content"]]


def chunk(dataset: pd.DataFrame, tags: list = TAGS):
    # Genera chunks cortando por tags html
    """Genera un DataFrame con una fila por chunk.

    Args:
        dataset: DataFrame de documentos (load_dataset, opcionalmente con enrich_dataset).
        tags: encabezados que cortan los chunks.

    Returns:
        DataFrame con las columnas del documento de origen más 'doc_id', 'chunk_id' (posición
        dentro del documento), 'heading', 'level' y 'text'. El texto pasa por clean_content;
        la columna 'document' queda sin modificar.
    """
    nested_chunks = dataset.document\
        .apply(lambda md: clean_content(md))\
        .apply(lambda md: chunks_by_tags(md, tags))

    # Convierte lista de listas en una sola serie
    chunks = nested_chunks.explode().dropna()
    chunks_df = pd.DataFrame(chunks.tolist(), index=chunks.index)
    chunks_df["chunk_id"] = chunks_df.groupby(level=0).cumcount()
    return (
        dataset
        .join(chunks_df, how="inner")                                # una fila por chunk
        .rename_axis("doc_id")
        .reset_index()
    )
