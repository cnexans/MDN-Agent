"""Carga del dataset MDN y transformaciones, encadenables con DataFrame.pipe:

    dataset = load_dataset().pipe(enrich_dataset)
    chunks = dataset.pipe(chunk, tags=['h2', 'h3'])
"""
import glob
import re

import frontmatter
import pandas as pd
from bs4 import BeautifulSoup, Tag
from markdown import markdown

pattern_for_index = re.compile(r'^\./files\/en-us\/(.*)/index\.md$')
internal_link_pattern = re.compile(r'^\/en-US\/docs\/(.*)$')
data_uri_pattern = re.compile(r'data:[\w/+.-]+;base64,[A-Za-z0-9+/=]+')


def get_file_id(file: str):
    return pattern_for_index.match(file).group(1)


def load_dataset(pattern: str = './files/**/*.md'):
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
    return data_uri_pattern.sub('data:<omitted>', md)


def get_links(md: str):
    html = markdown(md, output_format='html')
    soup = BeautifulSoup(html, 'html.parser')
    links = soup.find_all('a', href=True)
    document_links = [{'caption': a.get_text(), 'href': a.get('href')} for a in links]

    def internal_href(s: str):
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
    links = dataset['document'].apply(get_links)

    slug_to_idx = {s.lower(): i for i, s in dataset["slug"].items()}

    def to_edges(internal_links):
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
    html = markdown(md, extensions=["fenced_code", "tables"])
    soup = BeautifulSoup(html, "html.parser")
    # intro antes del primer título
    sections = [{"heading": None, "level": None, "text": ""}]
    for el in soup.children:
        if not isinstance(el, Tag):
            continue
        if el.name in tags:
            sections.append({"heading": el.get_text(strip=True), "level": el.name, "text": ""})
        else:
            sections[-1]["text"] += el.get_text("\n") + "\n"
    return [s for s in sections if s["text"].strip() or s["heading"]]


def chunk(dataset: pd.DataFrame, tags: list = ['h2', 'h3']):
    # Genera chunks cortando por tags html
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
