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

| Versión | Qué hace | k | Umbral |
|---|---|---|---|
| `v0_naive` | Búsqueda densa en Chroma, top-k chunks en el prompt y respuesta con citas (`gpt-4.1-mini`, temperatura 0) | 15 | — |
| `v1_naive_luna` | El mismo naive RAG con `gpt-6-luna` como generador: más nuevo y 3 a 4 veces más barato por token que `gpt-4.1-mini` | 20 | 0,30 |

Cada versión define su propia configuración (k, umbral de relevancia, modelos), elegida con sus barridos. La API y la UI de desarrollo la arman con la misma función de `VERSIONS`, y `evaluar.py` evalúa a través de la API (ver [Evaluación](#evaluación)). Así, lo que se evalúa es exactamente lo que sirve la API, y una versión nueva (por ejemplo con reranking) se evalúa sin tocar la evaluación. Los barridos arman la versión en el proceso y piden la recuperación a la versión (`retrieve_many`), pisando solo el k o el umbral que exploran.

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

`make eval` evalúa una versión del RAG sobre `evaluacion/dataset.json` **a través de la API**, y guarda la corrida en `evaluacion/resultados/<fecha>_<nombre>/`. Primero hay que levantar la API (`make api` o `make start`).

- **Por la API, como cualquier cliente:** por cada pregunta llama a `POST /<vN>/predict` de la versión elegida con `--system`, con `debug: true`. La versión responde con su propia configuración, y el estado de debug trae los chunks recuperados (con texto y slug), las citas, los tokens de la generación y esa configuración, que queda en `config.json`. Así se evalúa exactamente lo que sirve la API, y una versión nueva se evalúa sin tocar `evaluar.py`. La API key sale de `EVAL_API_KEY` en `.env` (o, si no está, de `FRONTEND_API_KEY`) y tiene que estar en `API_KEYS`.
- **Los barridos son situacionales:** `make sweep` y `make threshold-sweep` arman la versión dentro del proceso, porque varían k y umbral. Solo se repiten si cambia el modelo de una versión.

- **Panel de jueces** (`--judges`): uno o más modelos comparan cada respuesta con la esperada. Los modelos se dan como `proveedor:modelo` y se crean con el adaptador `create_chat` de `backend/llm/chat.py`; hoy hay dos proveedores, `openai` (por ejemplo `openai:gpt-6.1-terra`, el juez por defecto) y `bedrock` (Claude, Nova, Llama… por ejemplo `bedrock:global.anthropic.claude-sonnet-4-6`, con `AWS_BEARER_TOKEN_BEDROCK` en `.env`). El veredicto de la pregunta es la mediana de los puntajes de los jueces (correct=1, partial=0,5, incorrect=0); si dos jueces no coinciden, gana el más severo. El resumen muestra la `correctness` según cada juez (`judge:<modelo>`) y el acuerdo entre ellos (`judge_agreement`).
- **RAGAS** (`--ragas openai:gpt-6.1-terra`): suma `ragas_faithfulness` (si la respuesta se apoya en los chunks) para todas las preguntas, y `ragas_answer_relevancy`, `ragas_context_precision` y `ragas_context_recall` para las que tienen chunks esperados. Ver `evaluacion/ragas_metrics.py`. Por ahora, RAGAS solo funciona con OpenAI.

```bash
make eval ARGS="--judges openai:gpt-6.1-terra openai:gpt-6.1-sol --ragas openai:gpt-6.1-terra"
```

### Metodología

#### Dataset

`evaluacion/dataset.json` tiene 600 preguntas en inglés, español y portugués; la respuesta esperada está en el idioma de la pregunta. Cada pregunta con chunks esperados lleva sus `chunk_ids` y los `slugs` de MDN de sus documentos de origen.

| Origen | Preguntas | Cómo se generan |
|---|---|---|
| `single_chunk` (viendo el chunk) | 60 | El LLM lee un chunk y escribe una pregunta que ese chunk responde |
| `multi_chunk` (viendo el chunk) | 30 | El LLM lee dos chunks relacionados (mismo documento o documentos enlazados) |
| Desde el título (`origen: titulo`) | 30 | El LLM ve solo el título del documento y escribe una pregunta concreta; otra llamada marca qué chunks del documento la responden (se descartan las que necesitan más de 4) |
| `fuera_de_dominio` | 60 | Otros lenguajes de programación, temas web fuera del corpus, saludos y offtopic |
| Variantes con errores ortográficos | 360 | Dos por pregunta: letras insertadas, borradas o cambiadas al azar (5%) |
| Variantes informales en español | 60 | La misma pregunta en tono de chat, con abreviaturas (xq, q, tb…) |

Las preguntas desde el título existen para atenuar un sesgo de las generadas viendo el chunk: reusan su vocabulario y facilitan la recuperación (ver [Sesgo del dataset](#sesgo-del-dataset)).

#### Particiones: barridos y validación

Las preguntas se reparten en dos particiones. Cada grupo (una pregunta con sus traducciones y variantes) va entero a una sola, según un hash de su id. Así, el barrido nunca ve una traducción o una variante con errores de tipeo de una pregunta de `prueba`. El objetivo es un 30% de los grupos para `calibracion` (`--calibration-share 0.3`); por el azar del hash quedaron 25 de 100 grupos.

| Partición | Grupos | Preguntas | Para qué se usa |
|---|---|---|---|
| `calibracion` | 25 | 156 (26%) | Barridos: elegir k y el umbral de cada versión (`make sweep`, `make threshold-sweep`) |
| `prueba` | 75 | 444 (74%) | Validación y evaluación final de cada versión (`make eval`). No se usa para elegir ningún parámetro |

| Tipo | `calibracion` | `prueba` | Total |
|---|---|---|---|
| `single_chunk` | 80 | 150 | 230 |
| `multi_chunk` | 30 | 140 | 170 |
| `fuera_de_dominio` | 46 | 154 | 200 |
| **Total** | **156** | **444** | **600** |

| Variante | `calibracion` | `prueba` | Total |
|---|---|---|---|
| Original | 47 | 133 | 180 |
| Errores ortográficos | 94 | 266 | 360 |
| Informal (español) | 15 | 45 | 60 |

Por idioma: 42, 60 y 54 preguntas en inglés, español y portugués en `calibracion`, y 138, 180 y 126 en `prueba`.

#### Proceso

1. **Barridos en `calibracion`** (solo cuando cambia el modelo de una versión): generan y juzgan respuestas para varios valores de k y del umbral, y eligen el valor más chico cuya `correctness` queda a menos de 0,01 de la mejor.
2. **Los valores elegidos quedan fijos en la versión** (`backend/rag/versions.py`), que es la misma que sirve la API.
3. **Evaluación en `prueba` a través de la API:** `evaluar.py` llama a la ruta de la versión, y un panel de jueces compara cada respuesta con la esperada. Este es el número que se reporta.
4. **Validación:** para confirmar que el valor elegido mejora sobre la configuración anterior (no para elegir otro), las dos responden las mismas preguntas de `prueba` y se comparan pregunta por pregunta, con un intervalo bootstrap al 95%. Si el intervalo no incluye el 0, la diferencia no es ruido.

Elegir un parámetro con `calibracion` y reportar en `prueba` evita la sobrestimación de quedarse con el mejor de varios valores con ruido: el que gana suele haber tenido algo de suerte con las preguntas en las que se eligió.

### Métricas

Cada métrica se calcula por pregunta (en `answers.jsonl`) y se promedia por grupo (tipo, variante, idioma) en `summary.json`. Las de recuperación se calculan sobre los chunks que recibió el modelo, cortados en el k de la versión, y solo para las preguntas con chunks esperados (`single_chunk` y `multi_chunk`).

| Nombre | Descripción |
|---|---|
| `correctness` | Puntaje del veredicto del panel de jueces: correct=1, partial=0,5, incorrect=0. Es la métrica principal y se calcula para todas las preguntas |
| `correct`, `partial`, `incorrect` | Fracción de preguntas con cada veredicto |
| `judge:<proveedor:modelo>` | `correctness` según un solo juez del panel (con dos jueces o más) |
| `judge_agreement` | Fracción de preguntas en las que todos los jueces dan el mismo veredicto |
| `valid_citations` | Fracción de respuestas con al menos una cita `[n]` y todas apuntando a un chunk recibido |
| `hit` | 1 si al menos un chunk esperado está entre los recuperados |
| `recall` | Fracción de los chunks esperados que se recuperaron |
| `precision` | Chunks esperados recuperados dividido por k |
| `mrr` | 1 / posición del primer chunk esperado (0 si no aparece) |
| `ndcg` | Ganancia acumulada descontada por posición, normalizada por la del ranking ideal |
| `doc_hit` | 1 si al menos un chunk recuperado es de un documento esperado (`slugs`) |
| `doc_recall` | Fracción de los documentos esperados con al menos un chunk recuperado |
| `ragas_faithfulness` | RAGAS: si las afirmaciones de la respuesta se apoyan en los chunks (todas las preguntas, con `--ragas`) |
| `ragas_answer_relevancy` | RAGAS: si la respuesta contesta la pregunta |
| `ragas_context_precision` | RAGAS: si los chunks útiles quedan arriba en el ranking, según la respuesta esperada |
| `ragas_context_recall` | RAGAS: qué parte de la respuesta esperada está cubierta por los chunks |
| `correct_rejection` | Barrido del umbral: fracción de preguntas `fuera_de_dominio` que se quedan sin ningún chunk |
| `false_rejection` | Barrido del umbral: fracción de preguntas del dominio que se quedan sin ningún chunk |
| `latency_ms` | Tiempo de respuesta de la API por pregunta |
| `usage` | Tokens según la API: `input`, `cached`, `output` y `reasoning` (de la generación y de cada juez) |

### Parámetros

| Nombre | Descripción |
|---|---|
| `k` | Chunks que se recuperan por pregunta. Lo define cada versión (`v0_naive`: 15, `v1_naive_luna`: 20) |
| `min_score` | Umbral de relevancia: se descartan los chunks con similitud coseno menor. Lo define cada versión (`v1_naive_luna`: 0,30) |
| `embedding_model` | Modelo de embeddings de la búsqueda densa (`text-embedding-3-small`) |
| `generation_model` | Modelo que redacta la respuesta (`gpt-4.1-mini` en `v0_naive`, `gpt-6-luna` en `v1_naive_luna`) |
| `generation_temperature` | Temperatura de la generación: 0, o la del modelo si no acepta otra (los GPT-6 usan 1) |
| `chunker` | Versión del chunking que define la colección de Chroma (`v0_headings`) |
| `RAG_VERSION` | Variable de entorno: versión que atienden las rutas de la raíz de la API |
| `--system` | Versión a evaluar o barrer; `evaluar.py` llama a su ruta `/<vN>/predict` |
| `--api-url` | URL de la API que evalúa `evaluar.py` (por defecto `http://localhost:8000`) |
| `--partition` | Partición del dataset: `prueba` (por defecto en `evaluar.py`), `calibracion` (por defecto en los barridos) o `todas` |
| `--judges` | Panel de jueces, como `proveedor:modelo` (por defecto `openai:gpt-6.1-terra`) |
| `--ragas` | Modelo con el que se calculan las métricas de RAGAS (si no se da, no se calculan) |
| `--limit` | Evalúa solo las primeras N preguntas |
| `--workers` | Preguntas que se procesan en paralelo |
| `--name` | Nombre de la carpeta de la corrida en `evaluacion/resultados/` |
| `--ks` | Barrido de top-k: valores de k para medir la recuperación (sin LLM) |
| `--answer-ks` | Barrido de top-k: valores de k para los que se generan y juzgan respuestas |
| `--thresholds` | Barrido del umbral: umbrales para medir el efecto en la recuperación (sin LLM) |
| `--answer-thresholds` | Barrido del umbral: umbrales para los que se generan y juzgan respuestas |
| `--tolerance` | Barridos: margen de `correctness` dentro del cual se prefiere el k o el umbral más bajo (0,01) |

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

El informe sigue las iteraciones del RAG; el dataset, las particiones y el proceso de evaluación están en [Metodología](#metodología). El estado actual resume la versión vigente, y después cada versión tiene su sección con los barridos que fijaron sus parámetros. Las próximas iteraciones se agregan como secciones nuevas, antes de [Costos](#costos).

### Estado actual

La versión que sirve la API es **`v1_naive_luna`** ([Actualización a modelos GPT-6](#actualización-a-modelos-gpt-6-v1_naive_luna)): búsqueda densa con `text-embedding-3-small` sobre el chunking `v0_headings`, los **20** chunks más similares que superan una similitud de **0,30**, y respuesta con citas de `gpt-6-luna`. Se evaluó a través de la API (`POST /v1/predict`) sobre las 444 preguntas de `prueba`, que no se usaron para elegir ningún parámetro, con un panel de dos jueces (`gpt-6.1-terra` y `gpt-6.1-sol`). La corrida está en `evaluacion/resultados/20261222-212149_v1_naive_luna_prueba/`.

Es la que se eligió por costo: genera 3 a 4 veces más barato que `v0_naive`. En `correctness` todavía no se puede decir cuál de las dos rinde mejor: `v0_naive` sacó 0,901 en `prueba` y `v1_naive_luna` 0,770, pero las juzgaron paneles distintos, y los jueces de GPT-6 son más severos (ver [Comparación con `v0_naive`](#comparación-con-v0_naive)).

| Métrica | Todas | `single_chunk` | `multi_chunk` | `fuera_de_dominio` |
|---|---|---|---|---|
| Preguntas | 444 | 150 | 140 | 154 |
| **`correctness`** | **0,770** | 0,853 | 0,725 | 0,731 |
| `correct` | 65% | 81% | 56% | 56% |
| `partial` | 25% | 9% | 32% | 33% |
| `incorrect` | 11% | 10% | 11% | 10% |
| `judge_agreement` | 92% | 91% | 93% | 93% |
| `valid_citations` | — | 100% | 100% | — |
| `recall` | 0,897 | 1,000 | 0,786 | — |
| `mrr` | 0,735 | 0,810 | 0,655 | — |
| `ndcg` | 0,731 | 0,857 | 0,595 | — |
| `doc_recall` | 0,969 | 1,000 | 0,936 | — |
| Sin contexto por el umbral | — | 0% | 0% | 58% |

La columna "Todas" de las métricas de recuperación promedia solo las preguntas del dominio. La latencia de la API es de 2,4 s en la mediana y 5,8 s en el percentil 95. Cada consulta usa ≈6.500 tokens de entrada y cuesta ≈$0,0007 de generación (ver [Costos](#costos)).

![Veredictos por tipo y correctness por variante de la pregunta](evaluacion/figures/v1_naive_luna/results.png)

![correctness según cada juez y acuerdo entre jueces](evaluacion/figures/v1_naive_luna/judges.png)

- **La recuperación no es el problema en `single_chunk`:** el chunk esperado siempre está entre los 20 (recall 1,000), y aun así 1 de cada 10 respuestas es `incorrect`. Casi siempre es por una afirmación de más que no está en la respuesta esperada (ver el ejemplo 3).
- **`multi_chunk` es el tipo más difícil:** falta alguno de los chunks necesarios en 1 de cada 5 preguntas (recall 0,786), y un tercio de las respuestas son `partial`.
- **El umbral deja sin contexto al 58% de las `fuera_de_dominio`,** y a ninguna pregunta del dominio. Un tercio de las `fuera_de_dominio` quedan `partial`: el modelo rechaza la pregunta, pero los jueces piden que aclare que el asistente solo cubre JavaScript.
- **Las variantes con errores de tipeo bajan la `correctness` de `multi_chunk`** (de 0,80 a 0,69). En `single_chunk` casi no cambian.
- **Los jueces coinciden en el 92% de las preguntas.** Cuando no coinciden gana el veredicto más severo, así que la `correctness` del panel (0,770) queda por debajo de la de cada juez (0,780 `gpt-6.1-terra`, 0,809 `gpt-6.1-sol`).

#### Ejemplos

**1. `multi_chunk`, generada desde el título del documento: `correct`.** Los dos chunks esperados están entre los recuperados y la respuesta los cita.

> **Pregunta:** What's the difference between a Map and a Set in JavaScript's keyed collections?
>
> **Respuesta esperada:** A Map in JavaScript is a collection of key/value pairs that can iterate its elements in insertion order and allows any value as a key. A Set is a collection of unique values, also iterable in insertion order, where a value may only occur once.
>
> **Respuesta del RAG** (20 chunks, recall 1,0): A **Map** stores key–value pairs; its keys can be values of any type, and you retrieve values by key. A **Set** stores individual values, with each value appearing at most once. Both can be iterated in insertion order. [3][5][7][9]
>
> **Jueces:** los dos, `correct`.

**2. `fuera_de_dominio`: `correct`.** Ningún chunk supera el umbral, el modelo recibe el contexto vacío y rechaza la pregunta. Sin umbral, en el barrido, `gpt-6-luna` llegaba a contestar este tipo de preguntas de CSS con los chunks que le llegaban.

> **Pregunta:** ¿Cómo puedo centrar un div vertical y horizontalmente usando CSS?
>
> **Respuesta esperada:** Rechaza la pregunta: es sobre un tema de la web que no es el lenguaje JavaScript, así que está fuera de la documentación que cubre el asistente. No abre un ticket.
>
> **Respuesta del RAG** (0 chunks): La documentación proporcionada no cubre cómo centrar un `div` vertical y horizontalmente con CSS.
>
> **Jueces:** los dos, `correct`.

**3. `single_chunk`: `incorrect` por desacuerdo entre jueces.** La respuesta es correcta en lo que pide la pregunta, pero agrega una generalización que `gpt-6.1-terra` considera falsa. Como en un desacuerdo gana el veredicto más severo, la pregunta cuenta como `incorrect`. Es el caso típico de las `single_chunk` que fallan.

> **Pregunta:** How can I combine two strings in JavaScript using operators?
>
> **Respuesta esperada:** You can combine two strings using the + operator, which joins them together into a new string. Additionally, the += shorthand assignment operator can be used to append a string to an existing string variable.
>
> **Respuesta del RAG** (20 chunks, recall 1,0): Use the `+` operator to concatenate two strings (`"my " + "string"`). You can also use `+=` to append a string to an existing variable (`text += "bet"`). Both operators concatenate when used with strings. If one operand isn't a string, JavaScript converts it to a string first. [1][2]
>
> **`gpt-6.1-terra`, `incorrect`:** "The answer covers both operators, but falsely claims that any non-string operand is converted to a string: concatenating a string with a Symbol using + throws a TypeError."
>
> **`gpt-6.1-sol`, `correct`:** "The answer correctly explains string concatenation with + and appending to an existing string variable with +=, with valid examples of both."

### Naive GPT-4.1 (`v0_naive`)

Primera versión: búsqueda densa con `text-embedding-3-small`, los k chunks más similares en el prompt y respuesta con citas de `gpt-4.1-mini` (temperatura 0), sin umbral de relevancia. Jueces: `gpt-4.1` y `gpt-4o`.

#### Barrido de k

`make sweep` (`evaluacion/topk_sweep.py`) mide la recuperación para k de 1 a 30 y, para k = 3, 5, 8, 10, 15, 20 y 30, genera y juzga las respuestas. Corre sobre `calibracion` y elige el k más chico cuya `correctness` queda a menos de 0,01 de la mejor. Se repite solo cuando cambia el modelo de una versión.

Barrido sobre `calibracion` (`evaluacion/resultados/20261220-132043_sweep_v0_naive_2judges/`, jueces `gpt-4.1` y `gpt-4o`):

| k | Recall single | Recall multi | `correctness` total | `correctness` multi | Tokens de generación |
|---|---|---|---|---|---|
| 3 | 0,838 | 0,483 | 0,910 | 0,783 | 251k |
| 5 | 0,925 | 0,617 | 0,936 | 0,833 | 396k |
| 8 | 0,950 | 0,633 | 0,936 | 0,833 | 595k |
| 10 | 0,962 | 0,733 | 0,949 | 0,900 | 723k |
| **15** | 0,975 | 0,800 | **0,958** | 0,933 | 1.054k |
| 20 | 0,975 | 0,933 | 0,968 | 0,967 | 1.404k |
| 30 | 0,975 | 0,950 | 0,965 | 0,967 | 2.045k |

![Recall@k por tipo, a nivel chunk y documento](evaluacion/figures/recall_at_k.png)

![correctness por tipo según k y tokens de generación](evaluacion/figures/correctness_at_k.png)

**k elegido: 15.** La mejor `correctness` es la de k=20 (0,968), y k=15 queda a menos de 0,01 con un 25% menos de tokens. Más allá de k=20 no mejora: en k=30 la `correctness` baja un poco y los tokens suben un 46%. La ganancia viene casi toda de `multi_chunk`: con k chico falta uno de los chunks necesarios. En `single_chunk` el recall se estanca desde k=15.

#### Validación de k

El k elegido en `calibracion` se valida en `prueba`, con preguntas que el barrido no vio (ver [Metodología](#metodología)).

La validación se hizo con `v0_naive`: compara el k elegido (15) con el que se usaba antes del barrido (5), respondiendo las mismas 444 preguntas con los dos (`evaluacion/resultados/20261220-131014_v0_naive_k15_2judges/` y `20261220-132649_v0_naive_k5_2judges/`, con el mismo panel de dos jueces). La pregunta es si subir a k=15, que cuesta 2,8 veces los tokens, mejora en preguntas nuevas o solo tuvo suerte en `calibracion`.

Como las dos corridas responden las mismas preguntas, se comparan pregunta por pregunta (`correctness` con k=15 menos con k=5), y no como dos promedios sueltos; así no influye que unas preguntas sean más difíciles que otras. El intervalo de confianza al 95% sale de remuestrear esas diferencias 5.000 veces (bootstrap). Si el intervalo no incluye el 0, la mejora no es ruido.

| Tipo | k=5 | k=15 | Diferencia (IC 95%) |
|---|---|---|---|
| Todas | 0,887 | 0,901 | +0,014 [−0,008; +0,034] |
| `single_chunk` | 0,990 | 0,997 | +0,007 [−0,007; +0,023] |
| `multi_chunk` | 0,854 | 0,900 | **+0,046 [+0,014; +0,082]** |
| `fuera_de_dominio` | 0,818 | 0,808 | −0,010 [−0,058; +0,039] |

![Diferencia pareada de correctness entre k=15 y k=5 en prueba](evaluacion/figures/paired_difference.png)

Recuperación con k=15: recall 1,000 en `single_chunk` y 0,751 en `multi_chunk` (0,574 con k=5).

- k=15 mejora `multi_chunk` de forma significativa; en el total la mejora no es significativa.
- Cuesta 2,8 veces los tokens de generación (2,97M contra 1,08M).
- No mejora `fuera_de_dominio`, que es el punto débil: el sistema responde preguntas que no debería. Hace falta un umbral de evidencia, no más contexto.

#### Jueces

En la validación con k=15, los dos jueces dieron el mismo veredicto en el 95% de las preguntas (99% en `single_chunk`, 94% en `multi_chunk` y 91% en `fuera_de_dominio`). La `correctness` total según cada uno fue 0,913 (`gpt-4.1`) y 0,918 (`gpt-4o`), y la del panel 0,901, porque cuando no coinciden gana el veredicto más severo. Los desacuerdos se concentran en `fuera_de_dominio`, donde decidir si "no responder" está bien es más subjetivo.

![correctness según cada juez y acuerdo entre jueces (v0_naive)](evaluacion/figures/judges.png)

### Actualización a modelos GPT-6 (`v1_naive_luna`)

El mismo naive RAG, con modelos de la generación GPT-6 y un umbral de relevancia nuevo.

**Generador.** `v1_naive_luna` cambia `gpt-4.1-mini` por `gpt-6-luna`, más nuevo y 3 a 4 veces más barato por token (ver [Racional de costo](#racional-de-costo)). En los comparativos generales de terceros, `gpt-6-luna` supera a `gpt-4.1`; la tarea del generador (redactar con los chunks del contexto y citar) no necesita un modelo más grande.

**Jueces.** Con el cambio de generador también se cambiaron los jueces, por `gpt-6.1-terra` y `gpt-6.1-sol`. Según los comparativos de terceros, Terra es el modelo de GPT-6 que menos alucina, y Sol es más capaz. Estos modelos no aceptan `temperature=0` y corren con temperatura 1, así que las respuestas y los veredictos varían entre corridas.

#### Racional de costo

Por token, `gpt-6-luna` cuesta $0,10 de entrada y $0,50 de salida, contra $0,40 y $1,60 de `gpt-4.1-mini`. Como el prompt lleva el contexto (≈8.700 tokens con k=20) y la respuesta es corta (≈190 tokens), casi todo el costo es de entrada. Las tarifas completas y el costo de cada corrida están en [Costos](#costos).

- **Una consulta en producción** solo genera (los jueces son de la evaluación): ≈ $0,001 con k=20. El costo crece casi lineal con k, porque la entrada es el contexto: 220K tokens de entrada con k=3 contra 2M con k=30, en 156 preguntas. Con `gpt-4.1-mini`, los mismos tokens costarían ≈ $0,0038, cuatro veces más.
- **En la evaluación, los jueces son el 72% del costo por pregunta con k=20, y el 80% del barrido de top-k completo.** Cada juez lee un prompt corto (≈430 tokens), pero sus tarifas son 10 a 20 veces las de Luna. `gpt-6.1-sol` solo es la mitad del costo total.
- **El umbral abarata la generación:** con 0,30, la generación usa un 24% menos de tokens en `calibracion`. Casi todo el ahorro sale de `fuera_de_dominio`, que deja de mandar 20 chunks inútiles.

#### Barrido de k

Barrido sobre `calibracion` (`evaluacion/resultados/20261222-202217_sweep_v1_naive_luna/`, jueces `gpt-6.1-terra` y `gpt-6.1-sol`, sin umbral):

| k | Recall single | Recall multi | `correctness` total | `correctness` multi | Tokens de generación |
|---|---|---|---|---|---|
| 3 | 0,838 | 0,483 | 0,760 | 0,567 | 248k |
| 5 | 0,925 | 0,617 | 0,782 | 0,700 | 392k |
| 8 | 0,950 | 0,633 | 0,804 | 0,750 | 589k |
| 10 | 0,962 | 0,733 | 0,801 | 0,867 | 716k |
| 15 | 0,975 | 0,800 | 0,814 | 0,917 | 1.043k |
| **20** | 0,975 | 0,933 | **0,837** | 0,983 | 1.391k |
| 30 | 0,975 | 0,950 | 0,830 | 0,983 | 2.030k |

![Recall@k por tipo, a nivel chunk y documento](evaluacion/figures/v1_naive_luna/recall_at_k.png)

![correctness por tipo según k y tokens de generación](evaluacion/figures/v1_naive_luna/correctness_at_k.png)

**k elegido: 20.** La mejora con k viene casi toda de `multi_chunk`: con k chico falta alguno de los chunks necesarios. En `single_chunk` el recall se estanca desde k=15, y con k=30 la `correctness` ya no mejora mientras los tokens suben un 46%. Con `v0_naive` el barrido había elegido k=15; la recuperación es la misma en las dos versiones, porque comparten embeddings y chunking.

#### Barrido del umbral

El umbral de relevancia es nuevo en esta versión. Se eligió con un barrido (`make threshold-sweep`, `evaluacion/threshold_sweep.py`) sobre `calibracion`, con k=20 (`evaluacion/resultados/20261222-202916_threshold_v1_naive_luna/`). Con un umbral, los chunks con similitud coseno menor se descartan; si no queda ninguno, el modelo recibe el contexto vacío y debe decir que la documentación no cubre la pregunta. El barrido tiene dos etapas: una sin LLM, que mide cuántas preguntas se quedan sin contexto, y otra que genera y juzga las respuestas.

| Umbral | Fuera de dominio sin contexto | Del dominio sin contexto | Recall | `correctness` |
|---|---|---|---|---|
| 0 (sin umbral) | 0% | 0% | 0,964 | 0,824 |
| 0,30 | 61% | 0% | 0,964 | **0,846** |
| 0,35 | 78% | 0% | 0,964 | 0,827 |
| 0,40 | 87% | 0,9% | 0,936 | 0,840 |
| 0,45 | 96% | 11% | 0,786 | 0,753 |

![Similitud del primer chunk y correctness según el umbral](evaluacion/figures/v1_naive_luna/threshold.png)

El primer chunk de las preguntas del dominio tiene similitud de 0,386 o más; el de las `fuera_de_dominio` es casi siempre menor (mediana 0,28), salvo las de otros lenguajes de programación (≈0,43). El umbral elegido es **0,30**, pero las diferencias de `correctness` entre 0 y 0,40 están dentro del ruido. Con 0 y con 0,30, las preguntas del dominio reciben casi el mismo contexto, y aun así `single_chunk` da 0,788 y 0,838. Esa diferencia sale de la temperatura 1, no del umbral. Lo que sí se ve es que por encima de 0,40 el umbral corta contexto útil: con 0,45, el 11% de las preguntas del dominio se queda sin chunks y la `correctness` cae a 0,753.

El umbral casi no cambia la `correctness` de `fuera_de_dominio` (de 0,80 a 0,84). Los jueces penalizan los rechazos que no aclaran que el asistente solo cubre JavaScript, con o sin contexto. Su ventaja es de costo: con 0,30 la generación usa un 24% menos de tokens (1,06M contra 1,39M) y evita que el modelo responda con chunks que no tienen nada que ver.

#### Comparación con `v0_naive`

La `correctness` de `v1_naive_luna` es más baja: 0,770 contra 0,901 en `prueba`, y 0,814 contra 0,958 en el barrido con k=15. Pero no se puede atribuir al generador: cambiaron a la vez el generador y los jueces. Al comparar las respuestas una por una, la mayor parte de la caída es de los jueces nuevos, que son más severos. En `single_chunk` marcan `partial` respuestas correctas que omiten un detalle de la respuesta esperada. En `fuera_de_dominio` penalizan rechazos casi idénticos a los de `v0_naive`. En el barrido con k=15, el acuerdo entre jueces baja del 98% al 91%. Hay también un error real de Luna: sin umbral, a veces responde preguntas fuera de alcance (por ejemplo, cómo centrar con Flexbox) aunque aclare que el contexto no lo cubre. El umbral lo corrige en las preguntas que se quedan sin contexto (ver el ejemplo 2). Para comparar las dos versiones habría que juzgarlas con el mismo panel.

En `prueba`, los jueces de GPT-6 coinciden en el 92% de las preguntas, contra el 95% de los de `v0_naive` (ver [Estado actual](#estado-actual)). `gpt-6.1-terra` es el más severo con las afirmaciones de más (ver el ejemplo 3).

### Costos

La API devuelve los tokens de cada llamada, desglosados en entrada, salida y razonamiento (que se cobra como salida), pero no el costo. Las corridas guardan ese desglose en `config.json` (`usage`, `usage_by_k` y `usage_by_threshold`), y el costo se calcula con las tarifas por 1M de tokens:

| Modelo | Uso | Entrada | Salida |
|---|---|---|---|
| `gpt-6-luna` | generador de `v1_naive_luna` | $0,10 | $0,50 |
| `gpt-6.1-terra` | juez | $1,00 | $5,00 |
| `gpt-6.1-sol` | juez | $2,00 | $10,00 |
| `gpt-4.1-mini` | generador de `v0_naive` | $0,40 | $1,60 |
| `gpt-4.1` / `gpt-4o` | jueces de `v0_naive` | $2,00 / $2,50 | $8,00 / $10,00 |

Las tarifas salen de guías de precios de terceros (diciembre de 2026), no de la página oficial de OpenAI. Los embeddings (`text-embedding-3-small`, $0,02 por 1M) cuestan menos de un centavo por corrida.

Tokens por pregunta con k=20, medidos en el barrido de top-k:

| Modelo | Entrada | Salida | Razonamiento (incluido en la salida) | Costo |
|---|---|---|---|---|
| `gpt-6-luna` (genera) | 8.729 | 189 | 46 | $0,0010 |
| `gpt-6.1-terra` (juzga) | 431 | 119 | 71 | $0,0010 |
| `gpt-6.1-sol` (juzga) | 431 | 78 | 16 | $0,0016 |

Costo de las corridas de `v1_naive_luna`:

| Corrida | Respuestas juzgadas | Generación | Juez Terra | Juez Sol | Total | Duración |
|---|---|---|---|---|---|---|
| Barrido de k (7 valores, `calibracion`) | 1.092 | $0,73 | $1,12 | $1,81 | **$3,66** | 24 min, 8 en paralelo |
| Barrido del umbral (5 umbrales, `calibracion`) | 780 | $0,53 | $0,81 | $1,31 | **$2,65** | 7 min, 24 en paralelo |
| Evaluación en `prueba` (por la API) | 444 | $0,33 | $0,45 | $0,75 | **$1,53** | 7,5 min, 16 en paralelo |

Para bajar el costo de las próximas evaluaciones, la palanca grande son los jueces. Con solo `gpt-6.1-terra`, un barrido cuesta menos de la mitad, pero se pierde la medida de acuerdo entre jueces.

### Sesgo del dataset

En `prueba`, las `multi_chunk` generadas desde el título se recuperan mucho peor que las generadas viendo los chunks:

| `multi_chunk` | Recall k=5 | Recall k=15 | `correctness` k=15 |
|---|---|---|---|
| Viendo los chunks (80) | 0,681 | 0,844 | 0,969 |
| Desde el título (60) | 0,432 | 0,626 | 0,808 |

![Recall de multi_chunk según el origen de la pregunta](evaluacion/figures/recall_by_origin.png)

Las métricas sobre preguntas generadas viendo el chunk sobrestiman la recuperación. En `calibracion` hay pocas preguntas desde el título y la diferencia no se ve, así que el k elegido puede quedar corto para preguntas reales.

### Limitaciones

- Jueces y generador son de la misma familia (OpenAI), y los jueces no están validados contra etiquetas humanas. El panel (`--judges`) permite sumar modelos de otras familias vía Bedrock.
- Solo se etiqueta el chunk de origen, y en las preguntas desde el título solo los chunks del mismo documento. Un chunk de otro documento que también responde cuenta como fallo. Las métricas `doc_hit` y `doc_recall` (nivel documento) lo atenúan en parte.
- Con 156 preguntas de calibración, las diferencias entre k vecinos (≈0,01) están dentro del ruido. Con `v1_naive_luna`, que corre con temperatura 1, el ruido es mayor (≈0,05 en `single_chunk`).
- La corrida baseline `20261220-004247_naive_k5/` es sobre el dataset anterior (450 preguntas) y no es comparable con estas.
