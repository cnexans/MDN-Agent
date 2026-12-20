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
| `make generate-eval` | Genera las preguntas de evaluación (`single_chunk`, `multi_chunk`, preguntas escritas viendo solo el título del documento, distractoras `fuera_de_dominio` y variantes informales y con errores ortográficos), en inglés, español y portugués, y arma `evaluacion/dataset.json` |
| `make eval` | Evalúa el naive RAG sobre `evaluacion/dataset.json` y guarda la corrida en `evaluacion/resultados/` |
| `make sweep` | Barrido de top-k en la partición `calibracion`: métricas por k, k óptimo y `report.md` en `evaluacion/resultados/` |
| `make plots` | Gráficos del barrido y de la comparación en `prueba` (`evaluacion/figures/`), a partir de los resultados guardados |
| `make dev-ui` | UI de desarrollo en Streamlit: respuesta, chunks recuperados y prompt |
| `make start` | Levanta la API (`:8000`) y el frontend de chat (`:8501`); necesita `API_KEYS` y `FRONTEND_API_KEY` en `.env` (ver `.env.example`) |
| `make api` | Solo la API: `POST /predict`, `GET /health`, docs en `/docs` |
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

1. **Carga** (`backend/rag/ingestion/dataset.py`): lee los `index.md` de `files/`, con su frontmatter.
2. **Links**: separa links internos y externos, y resuelve los internos a aristas (`edges`) hacia otros documentos.
3. **Chunking**: corta cada documento por encabezados (`h2` y `h3` por defecto). Antes reemplaza las imágenes incrustadas en base64.
4. **CSV**: un chunk por fila, con id `<doc_id>#<nnn>`, tamaño en caracteres y en tokens, metadatos y links (en JSON).
5. **Ingesta** (`backend/rag/ingestion/ingestor.py`): embebe los chunks con el modelo inyectado (`backend/rag/embeddings.py`) y los guarda en la colección `mdn_<modelo>` de Chroma, con sus metadatos.

## Estructura

```
backend/
  rag/
    embeddings.py   modelos de embeddings (compartido)
    ingestion/      carga, chunking, ingesta en Chroma, métricas y CLI (main.py)
    retrieval/      recuperación de chunks (dense.py: búsqueda por embeddings en Chroma)
    naive/          naive RAG: top-k chunks en el prompt y respuesta con citas
  llm/            modelos de chat (OpenAI)
  api/            API (FastAPI): POST /predict, GET /health
frontend/       chat (app.py, habla con la API) y UI de desarrollo (dev_ui.py)
evaluacion/     dataset.json, evaluar.py, topk_sweep.py, plots.py, systems.py (sistemas a evaluar), resultados/, figures/ y generation/
tests/         tests unitarios (corren en CI en cada push)
notebooks/     notebook de exploración
files/         corpus de MDN
```

## Informe

### Dataset de evaluación

`evaluacion/dataset.json` tiene 600 preguntas en inglés, español y portugués; la respuesta esperada está en el idioma de la pregunta. Cada pregunta con chunks esperados lleva sus `chunk_ids` y los `slugs` de MDN de sus documentos de origen.

| Origen | Preguntas | Cómo se generan |
|---|---|---|
| `single_chunk` (viendo el chunk) | 60 | El LLM lee un chunk y escribe una pregunta que ese chunk responde |
| `multi_chunk` (viendo el chunk) | 30 | El LLM lee dos chunks relacionados (mismo documento o documentos enlazados) |
| Desde el título (`origen: titulo`) | 30 | El LLM ve solo el título del documento y escribe una pregunta concreta; otra llamada marca qué chunks del documento la responden (se descartan las que necesitan más de 4) |
| `fuera_de_dominio` | 60 | Otros lenguajes de programación, temas web fuera del corpus, saludos y offtopic |
| Variantes con errores ortográficos | 360 | Dos por pregunta: letras insertadas, borradas o cambiadas al azar (5%) |
| Variantes informales en español | 60 | La misma pregunta en tono de chat, con abreviaturas (xq, q, tb…) |

El 30% de los grupos (una pregunta con sus traducciones y variantes) va a `calibracion` (156 preguntas) y el resto a `prueba` (444). Las preguntas desde el título existen para atenuar un sesgo de las generadas viendo el chunk: reusan su vocabulario y facilitan la recuperación.

### Barrido de top-k

`make sweep` (`evaluacion/topk_sweep.py`) mide la recuperación para k de 1 a 20 y, para algunos k, genera y juzga las respuestas. Corre sobre `calibracion` y elige el k más chico cuya corrección media queda a menos de 0,01 de la mejor. El sistema se elige con `--system`; hoy solo existe `naive`, y los próximos se registran en `evaluacion/systems.py`.

Resultados en `calibracion` (`evaluacion/resultados/20261220-084216_sweep_naive/` y `20261220-084554_sweep_naive_k15-20/`):

| k | Recall single | Recall multi | Corrección | Corrección multi | Tokens de generación |
|---|---|---|---|---|---|
| 3 | 0,838 | 0,483 | 0,929 | 0,800 | 251k |
| 5 | 0,925 | 0,617 | 0,942 | 0,883 | 396k |
| 8 | 0,950 | 0,633 | 0,942 | 0,850 | 594k |
| 10 | 0,962 | 0,733 | 0,955 | 0,917 | 722k |
| 15 | 0,975 | 0,800 | 0,965 | 0,950 | 1.055k |
| 20 | 0,975 | 0,933 | 0,968 | 0,967 | 1.404k |

![Recall@k por tipo, a nivel chunk y documento](evaluacion/figures/recall_at_k.png)

![Corrección por tipo según k y tokens de generación](evaluacion/figures/correctness_at_k.png)

**k elegido: 15.** La ganancia viene casi toda de `multi_chunk`: con k chico falta uno de los chunks necesarios. En `single_chunk` el recall se estanca desde k=10 y la corrección casi no cambia.

### Confirmación en `prueba`

Con el k elegido en calibración se evaluó `prueba` (444 preguntas), contra k=5 sobre las mismas preguntas (`evaluacion/resultados/20261220-085045_naive_k15/` y `20261220-085024_naive_k5/`). La diferencia es pareada por pregunta, con intervalo bootstrap al 95% (5.000 remuestreos de preguntas):

| Tipo | k=5 | k=15 | Diferencia (IC 95%) |
|---|---|---|---|
| Todas | 0,898 | 0,909 | +0,011 [−0,010; +0,033] |
| `single_chunk` | 0,987 | 1,000 | +0,013 [0,000; +0,033] |
| `multi_chunk` | 0,871 | 0,911 | **+0,039 [+0,004; +0,079]** |
| `fuera_de_dominio` | 0,834 | 0,818 | −0,016 [−0,065; +0,029] |

![Diferencia pareada de corrección entre k=15 y k=5 en prueba](evaluacion/figures/paired_difference.png)

Recuperación con k=15: recall 1,000 en `single_chunk` y 0,751 en `multi_chunk` (0,574 con k=5).

- k=15 mejora `multi_chunk` de forma significativa; en el total la mejora no es significativa.
- Cuesta 2,8 veces los tokens de generación (2,98M contra 1,08M).
- No mejora `fuera_de_dominio`, que es el punto débil: el sistema responde preguntas que no debería. Hace falta un umbral de evidencia, no más contexto.

### Sesgo del dataset

En `prueba`, las `multi_chunk` generadas desde el título se recuperan mucho peor que las generadas viendo los chunks:

| `multi_chunk` | Recall k=5 | Recall k=15 | Corrección k=15 |
|---|---|---|---|
| Viendo los chunks (80) | 0,681 | 0,844 | 0,981 |
| Desde el título (60) | 0,432 | 0,626 | 0,817 |

![Recall de multi_chunk según el origen de la pregunta](evaluacion/figures/recall_by_origin.png)

Las métricas sobre preguntas generadas viendo el chunk sobrestiman la recuperación. En `calibracion` hay pocas preguntas desde el título y la diferencia no se ve, así que el k elegido puede quedar corto para preguntas reales.

### Limitaciones

- Juez y generador son de la misma familia (`gpt-4.1` y `gpt-4.1-mini`). El juez no está validado contra etiquetas humanas.
- Solo se etiqueta el chunk de origen, y en las preguntas desde el título solo los chunks del mismo documento. Un chunk de otro documento que también responde cuenta como fallo. Las métricas `doc_hit` y `doc_recall` (nivel documento) lo atenúan en parte.
- Con 156 preguntas de calibración, las diferencias entre k vecinos (≈0,01) están dentro del ruido.
- La corrida baseline `20261220-004247_naive_k5/` es sobre el dataset anterior (450 preguntas) y no es comparable con estas.
