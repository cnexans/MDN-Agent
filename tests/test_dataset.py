import pandas as pd
import pytest

from backend.rag.chunking.v0_headings import chunk, chunks_by_tags
from backend.rag.ingestion.dataset import (
    clean_content,
    enrich_dataset,
    get_file_id,
    get_links,
    load_dataset,
)

DATA_URI = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="

COLOR_BODY = f"""Intro de color.
Ver [margin](/en-US/docs/Web/CSS/margin#syntax) y de nuevo [margin otra vez](/en-US/docs/Web/CSS/margin).
También [externo](https://example.com) y [roto](/en-US/docs/Web/CSS/no_existe).

## Syntax

Texto de syntax.

### Values

Texto de values.

## Examples

```bash
# no es un titulo
echo hola
```
"""

MARGIN_BODY = """Intro de margin.
Vuelve a [color](/en-US/docs/Web/CSS/COLOR) (con otras mayúsculas).
<a name="sin-href">ancla sin href</a>

## Syntax

Texto de margin.
"""

OTHER_BODY = f"""Intro de other.

```css
a {{ background-image: url("{DATA_URI}"); }}
```
"""


def write_doc(root, file_id, slug, body):
    path = root / "files" / "en-us" / file_id / "index.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\ntitle: {slug}\nslug: {slug}\npage-type: css-property\n---\n\n{body}\n",
        encoding="utf-8",
    )


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """Tres documentos mínimos en ./files/en-us/... (load_dataset espera esa ruta relativa)."""
    write_doc(tmp_path, "web/css/margin", "Web/CSS/margin", MARGIN_BODY)   # escritos fuera de orden a propósito
    write_doc(tmp_path, "web/css/color", "Web/CSS/color", COLOR_BODY)
    write_doc(tmp_path, "web/other", "Web/other", OTHER_BODY)
    monkeypatch.chdir(tmp_path)
    return tmp_path


# --- carga -----------------------------------------------------------------

def test_get_file_id():
    assert get_file_id("./files/en-us/web/css/color/index.md") == "web/css/color"


def test_load_dataset_indexes_by_file_id_in_sorted_order(corpus):
    dataset = load_dataset()
    assert list(dataset.index) == ["web/css/color", "web/css/margin", "web/other"]


def test_load_dataset_columns_and_metadata(corpus):
    dataset = load_dataset()
    row = dataset.loc["web/css/color"]
    assert row.slug == "Web/CSS/color"
    assert row.title == "Web/CSS/color"
    assert row.page_type == "css-property"
    assert row.document.startswith("Intro de color.")
    assert row.raw_metadata["slug"] == "Web/CSS/color"
    assert dataset.columns.is_unique


def test_load_dataset_is_deterministic(corpus):
    pd.testing.assert_index_equal(load_dataset().index, load_dataset().index)


# --- limpieza y links ------------------------------------------------------

def test_clean_content_replaces_data_uris_only():
    md = f'url("{DATA_URI}") y texto normal'
    assert clean_content(md) == 'url("data:<omitted>") y texto normal'


def test_get_links_splits_internal_and_external():
    md = (
        "[a](/en-US/docs/Web/CSS/margin#syntax) [b](https://example.com) "
        '<a name="x">sin href</a>'
    )
    links = get_links(md)
    assert links["internal_links"] == [{"caption": "a", "href": "Web/CSS/margin#syntax"}]
    assert links["external_links"] == [{"caption": "b", "href": "https://example.com"}]


def test_get_links_without_links():
    assert get_links("solo texto") == {"external_links": [], "internal_links": []}


# --- enriquecimiento (edges) -----------------------------------------------

def test_enrich_dataset_resolves_edges(corpus):
    enriched = load_dataset().pipe(enrich_dataset)
    # color enlaza dos veces a margin (una con ancla): una sola arista; el link roto se descarta
    assert enriched.loc["web/css/color", "edges"] == ["web/css/margin"]
    # margin enlaza a COLOR en mayúsculas: se resuelve igual
    assert enriched.loc["web/css/margin", "edges"] == ["web/css/color"]
    assert enriched.loc["web/other", "edges"] == []


def test_enrich_dataset_keeps_links_columns(corpus):
    enriched = load_dataset().pipe(enrich_dataset)
    color = enriched.loc["web/css/color"]
    assert len(color.internal_links) == 3
    assert [l["href"] for l in color.external_links] == ["https://example.com"]


def test_enrich_dataset_does_not_mutate_input(corpus):
    dataset = load_dataset()
    columns_before = list(dataset.columns)
    enrich_dataset(dataset)
    assert list(dataset.columns) == columns_before


# --- chunking --------------------------------------------------------------

def test_chunks_by_tags_h2_only_keeps_h3_inside_section():
    chunks = chunks_by_tags(COLOR_BODY, ["h2"])
    assert [c["heading"] for c in chunks] == [None, "Syntax", "Examples"]
    assert [c["level"] for c in chunks] == [None, "h2", "h2"]
    syntax = chunks[1]["text"]
    assert "Texto de syntax." in syntax and "Values" in syntax and "Texto de values." in syntax


def test_chunks_by_tags_h2_and_h3_split_sections():
    chunks = chunks_by_tags(COLOR_BODY, ["h2", "h3"])
    assert [c["heading"] for c in chunks] == [None, "Syntax", "Values", "Examples"]
    assert [c["level"] for c in chunks] == [None, "h2", "h3", "h2"]
    assert "Texto de values." in chunks[2]["text"]
    assert "Texto de syntax." not in chunks[2]["text"]


def test_chunks_by_tags_text_starts_with_heading():
    chunks = chunks_by_tags(COLOR_BODY, ["h2", "h3"])
    for c in chunks[1:]:
        assert c["text"].startswith(c["heading"] + "\n")


def test_chunks_by_tags_h2_does_not_include_its_h3():
    syntax = chunks_by_tags(COLOR_BODY, ["h2", "h3"])[1]
    assert syntax["heading"] == "Syntax"
    assert "Texto de syntax." in syntax["text"]
    assert "Values" not in syntax["text"] and "Texto de values." not in syntax["text"]


def test_chunks_by_tags_h2_with_only_h3_children_is_dropped():
    md = "## Examples\n\n### First\n\nUno.\n\n### Second\n\nDos.\n"
    chunks = chunks_by_tags(md, ["h2", "h3"])
    assert [c["heading"] for c in chunks] == ["First", "Second"]
    assert chunks[0]["text"] == "First\nUno.\n"


def test_chunks_by_tags_drops_sections_without_content():
    md = "Intro.\n\n## Vacía\n\n## Llena\n\nTexto.\n\n## Solo subtítulos\n\n### Tampoco\n"
    chunks = chunks_by_tags(md, ["h2", "h3"])
    assert [c["heading"] for c in chunks] == [None, "Llena"]


def test_chunks_by_tags_ignores_hash_inside_code_fence():
    chunks = chunks_by_tags(COLOR_BODY, ["h2", "h3"])
    assert "no es un titulo" not in [c["heading"] for c in chunks]
    assert "# no es un titulo" in chunks[-1]["text"]


def test_chunks_by_tags_first_chunk_is_intro_without_heading():
    first = chunks_by_tags(COLOR_BODY, ["h2"])[0]
    assert first["heading"] is None and first["level"] is None
    assert first["text"].startswith("Intro de color.")


def test_chunks_by_tags_empty_document():
    assert chunks_by_tags("", ["h2"]) == []


def test_chunks_by_tags_document_without_headings_is_one_chunk():
    chunks = chunks_by_tags("Solo un párrafo.", ["h2", "h3"])
    assert len(chunks) == 1 and chunks[0]["heading"] is None


def test_chunk_one_row_per_chunk(corpus):
    chunks = load_dataset().pipe(enrich_dataset).pipe(chunk, tags=["h2", "h3"])
    assert chunks.groupby("doc_id").size().to_dict() == {
        "web/css/color": 4, "web/css/margin": 2, "web/other": 1,
    }


def test_chunk_tags_parameter_changes_granularity(corpus):
    dataset = load_dataset()
    assert len(dataset.pipe(chunk, tags=["h2"])) == 6
    assert len(dataset.pipe(chunk, tags=["h2", "h3"])) == 7


def test_chunk_default_tags_are_h2_and_h3(corpus):
    dataset = load_dataset()
    pd.testing.assert_frame_equal(
        dataset.pipe(chunk)[["doc_id", "chunk_id", "heading", "text"]],
        dataset.pipe(chunk, tags=["h2", "h3"])[["doc_id", "chunk_id", "heading", "text"]],
    )


def test_chunk_id_counts_from_zero_within_each_document(corpus):
    chunks = load_dataset().pipe(chunk)
    for _, group in chunks.groupby("doc_id"):
        assert group["chunk_id"].tolist() == list(range(len(group)))


def test_chunk_keeps_document_columns_and_original_document(corpus):
    chunks = load_dataset().pipe(enrich_dataset).pipe(chunk)
    colors = chunks[chunks.doc_id == "web/css/color"]
    assert (colors.slug == "Web/CSS/color").all()
    assert (colors.document == colors.document.iloc[0]).all()      # documento padre completo, sin cortar
    assert colors.document.iloc[0].startswith("Intro de color.")
    assert {"edges", "internal_links", "external_links"} <= set(chunks.columns)


def test_chunk_text_is_cleaned_but_document_is_not(corpus):
    chunks = load_dataset().pipe(chunk)
    other = chunks[chunks.doc_id == "web/other"].iloc[0]
    assert "base64" not in other.text and "data:<omitted>" in other.text
    assert "base64" in other.document


def test_chunk_does_not_mutate_input(corpus):
    dataset = load_dataset()
    columns_before = list(dataset.columns)
    dataset.pipe(chunk)
    assert list(dataset.columns) == columns_before


def test_pipeline_is_reproducible(corpus):
    cols = ["doc_id", "chunk_id", "heading", "level", "text"]
    first = load_dataset().pipe(enrich_dataset).pipe(chunk)[cols]
    second = load_dataset().pipe(enrich_dataset).pipe(chunk)[cols]
    pd.testing.assert_frame_equal(first, second)
