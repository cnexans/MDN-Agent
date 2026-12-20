# MDN-Agent

Asistente sobre la documentación de MDN Web Docs con RAG: el corpus (por defecto la JavaScript Guide, `files/en-us/web/javascript/guide/`) se parte en chunks, se embebe y se guarda en Chroma, junto con los links entre documentos.

## Instalación

```bash
make install
```

Crea `.venv` e instala `requirements.txt`. La ingesta usa la API de OpenAI: definí la clave en un archivo `.env` en la raíz:

```
OPENAI_API_KEY=...
```

## Uso

Los comandos se corren desde la raíz del repo.

| Comando | Qué hace |
|---|---|
| `make rag` | Pipeline completo: genera `data/chunks/chunks.csv` y carga los embeddings en Chroma (`data/chroma`) |
| `make generate-eval` | Genera las preguntas de evaluación (`single_chunk`, `multi_chunk`, distractoras `fuera_de_dominio` y variantes con errores ortográficos), en inglés, español y portugués, y arma `evaluacion/dataset.json` |
| `make eval` | Evalúa el naive RAG sobre `evaluacion/dataset.json` y guarda la corrida en `evaluacion/resultados/` |
| `make dev-ui` | UI de desarrollo en Streamlit: respuesta, chunks recuperados y prompt |
| `make test` | Corre los tests unitarios |

Las opciones del pipeline se pasan con `ARGS`:

```bash
make rag ARGS="--dry-run"              # solo métricas, sin escribir nada ni llamar a la API
make rag ARGS="--step chunk"           # solo el CSV de chunks
make rag ARGS="--step ingest"          # solo Chroma, a partir del CSV
make rag ARGS="--step chunk --tags h2" # chunks cortando solo por h2
```

Más ejemplos en los comentarios del `Makefile`, y todas las opciones con `make rag ARGS="--help"`.

## Pipeline

1. **Carga** (`backend/rag/dataset.py`): lee los `index.md` de `files/`, con su frontmatter.
2. **Links**: separa links internos y externos, y resuelve los internos a aristas (`edges`) hacia otros documentos.
3. **Chunking**: corta cada documento por encabezados (`h2` y `h3` por defecto). Antes reemplaza las imágenes incrustadas en base64.
4. **CSV**: un chunk por fila, con id `<doc_id>#<nnn>`, tamaño en caracteres y en tokens, metadatos y links (en JSON).
5. **Ingesta** (`backend/rag/ingestor.py`): embebe los chunks con el modelo inyectado (`backend/rag/embeddings.py`) y los guarda en la colección `mdn_<modelo>` de Chroma, con sus metadatos.

## Estructura

```
backend/rag/   carga, chunking, embeddings, ingesta, métricas y CLI (main.py)
tests/         tests unitarios (corren en CI en cada push)
notebooks/     notebook de exploración
files/         corpus de MDN
```
