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
| `make rag` | Pipeline completo: genera `data/chunks/<chunking>/chunks.csv` y carga los embeddings en Chroma (`data/chroma`, colección `mdn_<chunking>_<modelo>`) |
| `make generate-eval` | Genera las preguntas de evaluación (`single_chunk`, `multi_chunk`, preguntas escritas viendo solo el título del documento, distractoras `fuera_de_dominio` y variantes informales y con errores ortográficos), en inglés, español y portugués, y arma `evaluacion/dataset.json` |
| `make eval` | Evalúa una versión del RAG (por defecto `v1_naive_luna`) sobre `evaluacion/dataset.json` y guarda la corrida en `evaluacion/resultados/` |
| `make sweep` | Barrido de top-k en la partición `calibracion`: métricas por k, k óptimo y `report.md` en `evaluacion/resultados/` |
| `make plots` | Gráficos del barrido y de la comparación en `prueba` (`evaluacion/figures/`), a partir de los resultados guardados |
| `make dev-ui` | UI de desarrollo en Streamlit (`:8502`): respuesta, chunks recuperados y prompt |
| `make corpus-ui` | Explorador del corpus de MDN (`:8503`): documentos y los chunks que genera cada versión del chunking |
| `make eval-ui` | Explorador del dataset de evaluación (`:8504`): filtros, chunks esperados y variantes de cada pregunta |
| `make start` | Levanta la API (`:8000`) y el frontend de chat (`:8501`); necesita `API_KEYS` y `FRONTEND_API_KEY` en `.env` (ver `.env.example`) |
| `make api` | Solo la API: `POST /predict`, `GET /health`, docs en `/docs` (ver [Versiones del RAG](#versiones-del-rag)) |
| `make test` | Corre los tests unitarios |

Las opciones del pipeline se pasan con `ARGS`:

```bash
make rag ARGS="--dry-run"              # solo métricas, sin escribir nada ni llamar a la API
make rag ARGS="--step chunk"           # solo el CSV de chunks
make rag ARGS="--step ingest"          # solo Chroma, a partir del CSV
make rag ARGS="--chunker v0_headings" # versión del chunking
```

Más ejemplos en los comentarios del `Makefile`, y todas las opciones con `make rag ARGS="--help"`.

## Versiones del RAG

Cada versión del RAG se llama `v<N>_<técnica>`, vive en `backend/rag/<nombre>/` y se registra en `backend/rag/versions.py`:

| Versión | Qué hace |
|---|---|
| `v0_naive` | Búsqueda densa en Chroma, top-k chunks en el prompt y respuesta con citas (`gpt-4.1-mini`, temperatura 0) |
| `v1_naive_luna` | El mismo naive RAG con `gpt-6-luna` como generador: más nuevo y 3 a 4 veces más barato por token que `gpt-4.1-mini` |

La API expone cada versión con su prefijo y, en la raíz, la versión elegida con `RAG_VERSION` (por defecto `v1_naive_luna`). Todas las rutas cumplen el contrato del TP:

| Ruta | Versión |
|---|---|
| `POST /predict`, `GET /health` | la de `RAG_VERSION` |
| `POST /v0/predict`, `GET /v0/health` | `v0_naive` |
| `POST /v1/predict`, `GET /v1/health` | `v1_naive_luna` |

Con `debug: true`, `state.version` dice qué versión respondió. La evaluación elige la versión con `--system` (`make eval ARGS="--system v0_naive"`; igual en `make sweep` y `make plots`).

## Versiones del chunking

El chunking también se versiona: cada versión se llama `v<N>_<estrategia>`, vive en `backend/rag/chunking/<nombre>/` y se registra en `backend/rag/chunking/versions.py`. Cada versión escribe su propio CSV (`data/chunks/<versión>/chunks.csv`) y su propia colección de Chroma (`mdn_<versión>_<modelo>`), así que se pueden comparar sin pisarse. Cada versión del RAG dice qué chunking usa.

| Versión | Qué hace | Usada por |
|---|---|---|
| `v0_headings` | Un chunk por sección, cortando en `h2` y `h3`; cada chunk empieza con su título | `v0_naive` |

```bash
make rag ARGS="--chunker v0_headings"   # CSV + colección de esa versión
make corpus-ui                          # ver los documentos y sus chunks con cada versión
```

## Evaluación

`make eval` evalúa una versión del RAG sobre `evaluacion/dataset.json` y guarda la corrida en `evaluacion/resultados/<fecha>_<nombre>/`.

- **Panel de jueces** (`--judges`): uno o más modelos comparan cada respuesta con la esperada. Los modelos se dan como `proveedor:modelo` y se crean con el adaptador `create_chat` de `backend/llm/chat.py`; hoy hay dos proveedores, `openai` (por ejemplo `openai:gpt-6.1-terra`, el juez por defecto) y `bedrock` (Claude, Nova, Llama… por ejemplo `bedrock:global.anthropic.claude-sonnet-4-6`, con `AWS_BEARER_TOKEN_BEDROCK` en `.env`). El veredicto de la pregunta es la mediana de los puntajes de los jueces (correct=1, partial=0,5, incorrect=0); si dos jueces no coinciden, gana el más severo. El resumen muestra la corrección según cada juez (`judge:<modelo>`) y el acuerdo entre ellos (`judge_agreement`).
- **RAGAS** (`--ragas openai:gpt-6.1-terra`): suma `ragas_faithfulness` (si la respuesta se apoya en los chunks) para todas las preguntas, y `ragas_answer_relevancy`, `ragas_context_precision` y `ragas_context_recall` para las que tienen chunks esperados. Ver `evaluacion/ragas_metrics.py`. Por ahora, RAGAS solo funciona con OpenAI.

```bash
make eval ARGS="--judges openai:gpt-6.1-terra openai:gpt-6.1-sol --ragas openai:gpt-6.1-terra"
```

## Pipeline

1. **Carga** (`backend/rag/ingestion/dataset.py`): lee los `index.md` de `files/`, con su frontmatter.
2. **Links**: separa links internos y externos, y resuelve los internos a aristas (`edges`) hacia otros documentos.
3. **Chunking** (versionado, ver abajo): `v0_headings` corta cada documento por encabezados `h2` y `h3`. Antes reemplaza las imágenes incrustadas en base64.
4. **CSV**: un chunk por fila, con id `<doc_id>#<nnn>`, tamaño en caracteres y en tokens, metadatos y links (en JSON).
5. **Ingesta** (`backend/rag/ingestion/ingestor.py`): embebe los chunks con el modelo inyectado (`backend/rag/embeddings.py`) y los guarda en la colección `mdn_<modelo>` de Chroma, con sus metadatos.

## Estructura

```
backend/
  rag/
    embeddings.py   modelos de embeddings (compartido)
    chunking/       versiones del chunking (v0_headings/) y su registro (versions.py)
    ingestion/      carga, ingesta en Chroma, métricas y CLI (main.py)
    retrieval/      recuperación de chunks (dense.py: búsqueda por embeddings en Chroma)
    versions.py     registro de versiones del RAG (v0_naive, ...)
    v0_naive/       v0: naive RAG, top-k chunks en el prompt y respuesta con citas
  llm/            modelos de chat (OpenAI)
  api/            API (FastAPI): POST /predict, GET /health
frontend/       chat (app.py, habla con la API) y UI de desarrollo (dev_ui.py)
evaluacion/     dataset.json, evaluar.py, topk_sweep.py, plots.py, resultados/, figures/ y generation/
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

`make sweep` (`evaluacion/topk_sweep.py`) mide la recuperación para k de 1 a 30 y, para k = 3, 5, 8, 10, 15, 20 y 30, genera y juzga las respuestas. Corre sobre `calibracion` y elige el k más chico cuya corrección media queda a menos de 0,01 de la mejor. La versión se elige con `--system`; hoy solo existe `v0_naive`. Los gráficos se generan con `make plots`.

Resultados de `v0_naive` en `calibracion` (156 preguntas), con un panel de dos jueces, `gpt-4.1` y `gpt-4o` (`evaluacion/resultados/20261220-132043_sweep_v0_naive_2judges/`):

| k | Recall single | Recall multi | Corrección | Corrección multi | Tokens de generación |
|---|---|---|---|---|---|
| 3 | 0,838 | 0,483 | 0,910 | 0,783 | 251k |
| 5 | 0,925 | 0,617 | 0,936 | 0,833 | 396k |
| 8 | 0,950 | 0,633 | 0,936 | 0,833 | 595k |
| 10 | 0,962 | 0,733 | 0,949 | 0,900 | 723k |
| 15 | 0,975 | 0,800 | 0,958 | 0,933 | 1.054k |
| 20 | 0,975 | 0,933 | 0,968 | 0,967 | 1.404k |
| 30 | 0,975 | 0,950 | 0,965 | 0,967 | 2.045k |

![Recall@k por tipo, a nivel chunk y documento](evaluacion/figures/recall_at_k.png)

![Corrección por tipo según k y tokens de generación](evaluacion/figures/correctness_at_k.png)

**k elegido: 15.** La mejor corrección es la de k=20 (0,968), y k=15 queda a menos de 0,01 con un 25% menos de tokens. Más allá de k=20 no mejora: en k=30 la corrección baja un poco (en `single_chunk`, de 0,988 a 0,981) y los tokens suben un 46%. La ganancia viene casi toda de `multi_chunk`: con k chico falta uno de los chunks necesarios. En `single_chunk` el recall se estanca desde k=15.

Un barrido anterior con un solo juez (`gpt-4.1`, hasta k=20: `20261220-084216_sweep_naive/` y `20261220-084554_sweep_naive_k15-20/`) eligió el mismo k.

### Confirmación en `prueba`

Con el k elegido en calibración se evaluó `prueba` (444 preguntas) con el mismo panel de dos jueces, contra k=5 sobre las mismas preguntas (`evaluacion/resultados/20261220-131014_v0_naive_k15_2judges/` y `20261220-132649_v0_naive_k5_2judges/`). La diferencia es pareada por pregunta, con intervalo bootstrap al 95% (5.000 remuestreos de preguntas):

| Tipo | k=5 | k=15 | Diferencia (IC 95%) |
|---|---|---|---|
| Todas | 0,887 | 0,901 | +0,014 [−0,008; +0,034] |
| `single_chunk` | 0,990 | 0,997 | +0,007 [−0,007; +0,023] |
| `multi_chunk` | 0,854 | 0,900 | **+0,046 [+0,014; +0,082]** |
| `fuera_de_dominio` | 0,818 | 0,808 | −0,010 [−0,058; +0,039] |

![Diferencia pareada de corrección entre k=15 y k=5 en prueba](evaluacion/figures/paired_difference.png)

Recuperación con k=15: recall 1,000 en `single_chunk` y 0,751 en `multi_chunk` (0,574 con k=5).

- k=15 mejora `multi_chunk` de forma significativa; en el total la mejora no es significativa.
- Cuesta 2,8 veces los tokens de generación (2,97M contra 1,08M).
- No mejora `fuera_de_dominio`, que es el punto débil: el sistema responde preguntas que no debería. Hace falta un umbral de evidencia, no más contexto.

Las corridas anteriores con un solo juez (`20261220-085045_naive_k15/` y `20261220-085024_naive_k5/`) dieron la misma conclusión.

### Jueces

En `prueba` con k=15, los dos jueces dan el mismo veredicto en el 95% de las preguntas (99% en `single_chunk`, 94% en `multi_chunk` y 91% en `fuera_de_dominio`). La corrección total según cada uno es 0,913 (`gpt-4.1`) y 0,918 (`gpt-4o`); la del panel es 0,901, porque cuando no coinciden gana el veredicto más severo. Los desacuerdos se concentran en `fuera_de_dominio`, donde decidir si "no responder" está bien es más subjetivo.

![Corrección según cada juez y acuerdo entre jueces](evaluacion/figures/judges.png)

Los dos jueces son de OpenAI, la misma familia que el generador (`gpt-4.1-mini`); el adaptador ya admite jueces de otras familias vía Bedrock.

### Sesgo del dataset

En `prueba`, las `multi_chunk` generadas desde el título se recuperan mucho peor que las generadas viendo los chunks:

| `multi_chunk` | Recall k=5 | Recall k=15 | Corrección k=15 |
|---|---|---|---|
| Viendo los chunks (80) | 0,681 | 0,844 | 0,969 |
| Desde el título (60) | 0,432 | 0,626 | 0,808 |

![Recall de multi_chunk según el origen de la pregunta](evaluacion/figures/recall_by_origin.png)

Las métricas sobre preguntas generadas viendo el chunk sobrestiman la recuperación. En `calibracion` hay pocas preguntas desde el título y la diferencia no se ve, así que el k elegido puede quedar corto para preguntas reales.

### Limitaciones

- Jueces y generador son de la misma familia (OpenAI), y los jueces no están validados contra etiquetas humanas. El panel (`--judges`) permite sumar modelos de otras familias vía Bedrock.
- Solo se etiqueta el chunk de origen, y en las preguntas desde el título solo los chunks del mismo documento. Un chunk de otro documento que también responde cuenta como fallo. Las métricas `doc_hit` y `doc_recall` (nivel documento) lo atenúan en parte.
- Con 156 preguntas de calibración, las diferencias entre k vecinos (≈0,01) están dentro del ruido.
- La corrida baseline `20261220-004247_naive_k5/` es sobre el dataset anterior (450 preguntas) y no es comparable con estas.
