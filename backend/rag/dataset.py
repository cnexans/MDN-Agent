"""Carga del dataset MDN y transformaciones, encadenables con DataFrame.pipe:

    dataset = load_dataset().pipe(enrich_dataset)
    chunks = dataset.pipe(chunk, tags=['h2', 'h3'])
"""
import glob
import json
import re

import frontmatter
import pandas as pd
from bs4 import BeautifulSoup, Tag
from markdown import markdown

pattern_for_index = re.compile(r'^\./files\/en-us\/(.*)/index\.md$')
internal_link_pattern = re.compile(r'^\/en-US\/docs\/(.*)$')
data_uri_pattern = re.compile(r'data:[\w/+.-]+;base64,[A-Za-z0-9+/=]+')


def get_file_id(file: str):
    """Extrae el id del documento a partir de su ruta.

    Args:
        file: ruta con la forma './files/en-us/<id>/index.md'.

    Returns:
        El id, por ejemplo 'web/css/color'.
    """
    return pattern_for_index.match(file).group(1)


def load_dataset(pattern: str = './files/**/*.md'):
    """Carga el corpus: un documento por fila, con su contenido y su frontmatter.

    Los archivos se recorren ordenados, así el orden de las filas es el mismo en cada corrida.

    Args:
        pattern: glob de los archivos markdown. Debe producir rutas './files/en-us/<id>/index.md'.

    Returns:
        DataFrame indexado por id de documento (ver get_file_id).
    """
    files = sorted(glob.glob(pattern, recursive=True))  # sorted: mismo orden en cada corrida
    documents = []
    columns = [
        'file', 'document', 'raw_metadata', 'browser_compat', 'page_type',
        'short_title', 'sidebar', 'slug', 'spec_urls', 'status', 'title',
    ]
    index = []
    for file in files:
        with open(file, "r") as f:
            post = frontmatter.load(f)
            documents.append({
                'file': file,
                'document': post.content,
                'raw_metadata': post.metadata,
                'browser_compat': post.metadata.get('browser-compat'),
                'page_type': post.metadata.get('page-type'),
                'short_title': post.metadata.get('short-title'),
                'sidebar': post.metadata.get('sidebar'),
                'slug': post.metadata.get('slug'),
                'spec_urls': post.metadata.get('spec-urls'),
                'status': post.metadata.get('status'),
                'title': post.metadata.get('title'),
            })
            index.append(get_file_id(file))
    return pd.DataFrame(documents, index, columns)


def clean_content(md: str):
    """Reemplaza las imágenes incrustadas en base64 (data URIs) por 'data:<omitted>'.

    Args:
        md: texto markdown.

    Returns:
        El texto sin los data URIs.
    """
    return data_uri_pattern.sub('data:<omitted>', md)


def get_links(md: str):
    """Extrae los links de un documento y los separa en internos y externos.

    Args:
        md: texto markdown.

    Returns:
        Dict con 'internal_links' (links a /en-US/docs/, con 'href' sin ese prefijo) y
        'external_links'. Cada link es {'caption', 'href'}. Los <a> sin href se ignoran.
    """
    html = markdown(md, output_format='html')
    soup = BeautifulSoup(html, 'html.parser')
    links = soup.find_all('a', href=True)
    document_links = [{'caption': a.get_text(), 'href': a.get('href')} for a in links]

    def internal_href(s: str):
        """Devuelve la ruta que sigue a /en-US/docs/, o None si el link no es interno."""
        if internal_link_pattern.match(s) is None:
            return None
        return internal_link_pattern.match(s).group(1)

    external_links = [link for link in document_links if internal_href(link.get('href')) is None]
    internal_links = [{
        'caption': link.get('caption'),
        'href': internal_href(link.get('href'))}
        for link in document_links if internal_href(link.get('href')) is not None]
    return {'external_links': external_links, 'internal_links': internal_links}


def enrich_dataset(dataset: pd.DataFrame):
    """Agrega los links de cada documento y las aristas hacia otros documentos.

    Args:
        dataset: DataFrame de load_dataset.

    Returns:
        Un DataFrame nuevo con 'external_links', 'internal_links' y 'edges': los ids de los
        documentos enlazados que existen en el dataset, sin repetir. No modifica el original.
    """
    links = dataset['document'].apply(get_links)

    slug_to_idx = {s.lower(): i for i, s in dataset["slug"].items()}

    def to_edges(internal_links):
        """Convierte links internos en ids de documentos, sin ancla ni query y sin distinguir mayúsculas."""
        edges = []
        for link in internal_links:
            href = link["href"].split("#")[0].split("?")[0].strip("/").lower()
            idx = slug_to_idx.get(href)
            if idx is not None and idx not in edges:  # descarta destinos que no existen y duplicados
                edges.append(idx)
        return edges

    internal_links = links.apply(lambda l: l.get('internal_links'))
    return dataset.assign(
        external_links=links.apply(lambda l: l.get('external_links')),
        internal_links=internal_links,
        edges=internal_links.apply(to_edges),
    )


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


def chunk(dataset: pd.DataFrame, tags: list = ['h2', 'h3']):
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


# --- CSV de chunks ----------------------------------------------------------

# Columnas con listas o dicts: se guardan como JSON para que sobrevivan al CSV.
JSON_COLUMNS = ['status', 'browser_compat', 'spec_urls', 'edges', 'internal_links', 'external_links']
CSV_COLUMNS = [
    'id', 'doc_id', 'chunk_id', 'heading', 'level', 'text', 'n_chars', 'n_tokens',
    'slug', 'title', 'short_title', 'page_type', 'sidebar', 'file', *JSON_COLUMNS,
]
INT_COLUMNS = ['chunk_id', 'n_chars', 'n_tokens']


def add_token_counts(chunks: pd.DataFrame, count_tokens):
    """Agrega el tamaño de cada chunk en caracteres y en tokens.

    Args:
        chunks: DataFrame de chunk.
        count_tokens: función que recibe una lista de textos y devuelve la cantidad de tokens de cada uno.

    Returns:
        Un DataFrame nuevo con 'n_chars' y 'n_tokens'.
    """
    return chunks.assign(
        n_chars=chunks['text'].str.len(),
        n_tokens=count_tokens(chunks['text'].tolist()),
    )


def to_csv_frame(chunks: pd.DataFrame):
    """Prepara los chunks para guardarlos en CSV.

    Args:
        chunks: DataFrame con los tokens contados (add_token_counts).

    Returns:
        DataFrame con las columnas de CSV_COLUMNS, un 'id' único por chunk ('<doc_id>#<nnn>')
        y las columnas con listas o dicts (JSON_COLUMNS) serializadas como JSON.
    """
    out = chunks.assign(id=chunks['doc_id'] + '#' + chunks['chunk_id'].map('{:03d}'.format))
    for col in JSON_COLUMNS:
        out[col] = out[col].apply(lambda v: json.dumps(v, ensure_ascii=False, sort_keys=True, default=str))
    return out[CSV_COLUMNS]


def read_chunks_csv(path: str):
    """Lee un CSV escrito a partir de to_csv_frame.

    Args:
        path: ruta del CSV.

    Returns:
        DataFrame con los valores vacíos como '' y las columnas de INT_COLUMNS como enteros.
        Las columnas JSON quedan como texto.
    """
    chunks = pd.read_csv(path, dtype=str, keep_default_na=False)
    return chunks.astype({col: int for col in INT_COLUMNS})
