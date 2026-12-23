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
| `make eval` | Evalúa una versión del RAG (por defecto `v2a_rewrite_luna`) sobre `evaluacion/dataset.json` y guarda la corrida en `evaluacion/resultados/`; con `--fraction`, sobre una fracción para estimar rápido un cambio |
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

Cada versión del RAG se llama `v<N>_<técnica>`, su código vive en `backend/rag/v<N>_<técnica>/` y se registra en `backend/rag/versions.py`. Las variantes de una misma técnica (por ejemplo, con otro prompt) llevan una letra: `v2a_…`, `v2b_…`.

| Versión | Qué hace | k | Umbral |
|---|---|---|---|
| `v0_naive` | Búsqueda densa en Chroma, top-k chunks en el prompt y respuesta con citas (`gpt-4.1-mini`, temperatura 0) | 15 | — |
| `v1_naive_luna` | El mismo naive RAG con `gpt-6-luna` como generador: más nuevo y 3 a 4 veces más barato por token que `gpt-4.1-mini` | 20 | 0,30 |
| `v2a_rewrite_luna` | `v1_naive_luna` con reescritura de la query: `gpt-6-luna` convierte la pregunta en una query de búsqueda en inglés con los términos de la guía, y se busca con esa query | 20 | 0,30 |
| `v2b_hyde_luna` | Igual, con HyDE: se busca con un pasaje hipotético de la guía que respondería la pregunta | 20 | 0,30 |
| `v2c_multi_query_luna` | Igual, buscando con tres queries en inglés y con la pregunta original | 20 | 0,30 |

Cada versión define su propia configuración (k, umbral de relevancia, modelos), elegida con sus barridos. La API y la UI de desarrollo la arman con la misma función de `VERSIONS`, y `evaluar.py` evalúa a través de la API (ver [Evaluación](#evaluación)). Así, lo que se evalúa es exactamente lo que sirve la API, y una versión nueva (por ejemplo con reranking) se evalúa sin tocar la evaluación. Los barridos arman la versión en el proceso y piden la recuperación a la versión (`retrieve_many`), pisando solo el k o el umbral que exploran.

La API expone cada versión con su prefijo y, en la raíz, la versión elegida con `RAG_VERSION` (por defecto `v2a_rewrite_luna`). Todas las rutas cumplen el contrato del TP:

| Ruta | Versión |
|---|---|
| `POST /predict`, `GET /health` | la de `RAG_VERSION` |
| `POST /v0/predict`, `GET /v0/health` | `v0_naive` |
| `POST /v1/predict`, `GET /v1/health` | `v1_naive_luna` |
| `POST /v2a/predict`, `GET /v2a/health` | `v2a_rewrite_luna` |
| `POST /v2b/predict`, `GET /v2b/health` | `v2b_hyde_luna` |
| `POST /v2c/predict`, `GET /v2c/health` | `v2c_multi_query_luna` |

Con `debug: true`, `state.version` dice qué versión respondió y, en las versiones con reescritura, `state.rewrite` trae los textos con los que se buscó y los tokens de la reescritura. La evaluación elige la versión con `--system` (`make eval ARGS="--system v0_naive"`; igual en `make sweep` y `make plots`).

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
- **Modo fracción** (`--fraction 0.25`): para estimar si un cambio (otro modelo, otro prompt, otra versión) mejora sin pagar el eval completo. Evalúa esa fracción de los grupos de cada tipo; un grupo es una pregunta con sus traducciones y variantes, que no son independientes. Los grupos se eligen por hash con `--seed`, sin mirar la versión: dos versiones evaluadas con la misma fracción responden las mismas preguntas, y una fracción chica es parte de una grande. Con `--baseline <corrida>`, el resumen (`vs_baseline` en `summary.json`) compara la `correctness` y el recall contra los de otra corrida en las mismas preguntas, con la diferencia pareada y un IC bootstrap al 95% que remuestrea grupos. Con pocas preguntas el IC es ancho: sirve para descartar o priorizar cambios, y el número que se informa es el de la corrida completa.

- **Panel de jueces** (`--judges`): uno o más modelos comparan cada respuesta con la esperada. Los modelos se dan como `proveedor:modelo` y se crean con el adaptador `create_chat` de `backend/llm/chat.py`; hoy hay dos proveedores, `openai` (por ejemplo `openai:gpt-6.1-terra`, el juez por defecto) y `bedrock` (Claude, Nova, Llama… por ejemplo `bedrock:global.anthropic.claude-sonnet-4-6`, con `AWS_BEARER_TOKEN_BEDROCK` en `.env`). El veredicto de la pregunta es la mediana de los puntajes de los jueces (correct=1, partial=0,5, incorrect=0); si dos jueces no coinciden, gana el más severo. El resumen muestra la `correctness` según cada juez (`judge:<modelo>`) y el acuerdo entre ellos (`judge_agreement`).
- **RAGAS** (`--ragas openai:gpt-6.1-terra`): suma `ragas_faithfulness` (si la respuesta se apoya en los chunks) para todas las preguntas, y `ragas_answer_relevancy`, `ragas_context_precision` y `ragas_context_recall` para las que tienen chunks esperados. Ver `evaluacion/ragas_metrics.py`. Por ahora, RAGAS solo funciona con OpenAI.

```bash
make eval ARGS="--judges openai:gpt-6.1-terra openai:gpt-6.1-sol --ragas openai:gpt-6.1-terra"
make eval ARGS="--system v2b_hyde_luna --fraction 0.25 --baseline evaluacion/resultados/<última corrida completa>"
```

### Metodología

#### Cómo se generan las preguntas

`evaluacion/dataset.json` tiene 714 preguntas en inglés, español y portugués; la respuesta esperada está en el idioma de la pregunta. Cada pregunta con chunks esperados lleva sus `chunk_ids` y los `slugs` de MDN de sus documentos de origen. Las preguntas vienen de tres fuentes, para no medir el RAG solo con preguntas hechas a la medida de sus chunks:

1. **Generadas por un LLM a partir del corpus** (`make generate-eval`, con `gpt-6-luna` de OpenAI). Son la mayoría. El LLM lee chunks o títulos de la guía y escribe la pregunta y la respuesta esperada en los tres idiomas.
2. **Sin términos técnicos.** También las genera el LLM a partir de un chunk, pero sin palabras clave, objetos, métodos ni jerga de JavaScript: describen lo que se quiere hacer con palabras de todos los días, como alguien que no conoce el nombre de lo que busca. Por ejemplo, "¿cómo puedo reunir en grupos los artículos que tienen la misma categoría?" para `Map.groupBy`. Un control automático las rechaza si usan algún término de una lista en los tres idiomas (por ejemplo "map", "mapa", "array", "promesa") o un identificador del código del chunk; en ese caso se le pide al LLM una vez más y, si vuelve a fallar, se descartan.
3. **Escritas a mano desde otras fuentes**, en `evaluacion/manual_questions.jsonl`. Las ideas no salen del corpus sino de material externo sobre las "partes malas" de JavaScript: la charla *JavaScript: The Bad Parts* de Felix Geisendörfer (BerlinJS, 2012) y [un post sobre una charla de Douglas Crockford](https://www.botzilla.com/blog/archives/000749.html) (2012). Las escribió Claude (Anthropic), un LLM distinto del que generó el resto, con la guía del autor del TP: `parseInt` sin base, `0.1 + 0.2`, `this` en un método suelto, `==`, `var` y hoisting, `switch` sin `break`, `a = b = 0`, entre otros. Claude leyó los chunks y marcó a mano cuáles responden cada pregunta, sin usar el LLM de generación. Dos temas (el retraso mínimo de `setTimeout` y la sentencia `with`) no están en la guía: son de tipo `sin_cobertura`, y la respuesta correcta es decir que la documentación no lo cubre. También se intentó usar [un hilo de r/javascript](https://www.reddit.com/r/javascript/comments/jazc3c/askjs_javascript_what_are_nowadays_bad_parts/), pero Reddit bloqueó la descarga y no se usó.

El archivo manual admite preguntas escritas por personas: una pregunta por línea, con `id`, `tipo`, `idioma`, `pregunta`, `respuesta_esperada` y `chunk_ids` (y opcionalmente `grupo`, `autor` y `fuente`). Al armar el dataset (`make generate-eval ARGS="--types manual"`) se valida que los chunks existan y se completan la partición, el documento y los slugs.

| Origen | Preguntas | Cómo se generan |
|---|---|---|
| `single_chunk` (viendo el chunk) | 60 | El LLM lee un chunk y escribe una pregunta que ese chunk responde |
| `multi_chunk` (viendo el chunk) | 30 | El LLM lee dos chunks relacionados (mismo documento o documentos enlazados) |
| Desde el título (`origen: titulo`) | 30 | El LLM ve solo el título del documento y escribe una pregunta concreta; otra llamada marca qué chunks del documento la responden (se descartan las que necesitan más de 4) |
| Sin términos técnicos (`origen: sin_terminos`) | 60 | El LLM lee un chunk y escribe una pregunta sin términos técnicos (ver arriba). No tienen variantes |
| Manuales (`origen: manual`) | 54 | 18 temas × 3 idiomas, escritos por Claude desde fuentes externas: 6 `single_chunk`, 10 `multi_chunk` y 2 `sin_cobertura` por idioma. No tienen variantes |
| `fuera_de_dominio` | 60 | Otros lenguajes de programación, temas web fuera del corpus, saludos y offtopic |
| Variantes con errores ortográficos | 360 | Dos por pregunta: letras insertadas, borradas o cambiadas al azar (5%) |
| Variantes informales en español | 60 | La misma pregunta en tono de chat, con abreviaturas (xq, q, tb…) |

Las preguntas desde el título, las sin términos técnicos y las manuales existen para atenuar un sesgo de las generadas viendo el chunk: reusan su vocabulario y facilitan la recuperación (ver [Sesgo del dataset](#sesgo-del-dataset)). Las sin términos técnicos prueban si la búsqueda encuentra el chunk por el significado, y las manuales, si el RAG responde preguntas reales de desarrolladores que no se escribieron mirando la guía.

#### Particiones: barridos y validación

Las preguntas se reparten en dos particiones. Cada grupo (una pregunta con sus traducciones y variantes) va entero a una sola, según un hash de su id. Así, el barrido nunca ve una traducción o una variante con errores de tipeo de una pregunta de `prueba`. El objetivo es un 30% de los grupos para `calibracion` (`--calibration-share 0.3`); por el azar del hash quedaron 35 de 138 grupos.

| Partición | Grupos | Preguntas | Para qué se usa |
|---|---|---|---|
| `calibracion` | 35 | 186 (26%) | Barridos: elegir k y el umbral de cada versión (`make sweep`, `make threshold-sweep`) |
| `prueba` | 103 | 528 (74%) | Validación y evaluación final de cada versión (`make eval`). No se usa para elegir ningún parámetro |

| Tipo | `calibracion` | `prueba` | Total |
|---|---|---|---|
| `single_chunk` | 104 | 210 | 314 |
| `multi_chunk` | 33 | 161 | 194 |
| `fuera_de_dominio` | 46 | 154 | 200 |
| `sin_cobertura` | 3 | 3 | 6 |
| **Total** | **186** | **528** | **714** |

| Origen | `calibracion` | `prueba` | Total |
|---|---|---|---|
| Viendo el chunk (con sus variantes y las distractoras) | 126 | 374 | 500 |
| Desde el título | 30 | 70 | 100 |
| Sin términos técnicos | 12 | 48 | 60 |
| Manuales | 18 | 36 | 54 |

| Variante | `calibracion` | `prueba` | Total |
|---|---|---|---|
| Original | 77 | 217 | 294 |
| Errores ortográficos | 94 | 266 | 360 |
| Informal (español) | 15 | 45 | 60 |

Por idioma: 52, 70 y 64 preguntas en inglés, español y portugués en `calibracion`, y 166, 208 y 154 en `prueba`.

#### Proceso

1. **Barridos en `calibracion`** (solo cuando cambia el modelo de una versión): generan y juzgan respuestas para varios valores de k y del umbral, y eligen el valor más chico cuya `correctness` queda a menos de 0,01 de la mejor.
2. **Los valores elegidos quedan fijos en la versión** (`backend/rag/versions.py`), que es la misma que sirve la API.
3. **Evaluación en `prueba` a través de la API:** `evaluar.py` llama a la ruta de la versión, y un panel de jueces compara cada respuesta con la esperada. Este es el número que se reporta.
4. **Validación:** para confirmar que el valor elegido mejora sobre la configuración anterior (no para elegir otro), las dos responden las mismas preguntas de `prueba` y se comparan pregunta por pregunta, con un intervalo bootstrap al 95%. Si el intervalo no incluye el 0, la diferencia no es ruido.

Para elegir entre variantes de una versión nueva (por ejemplo, prompts) sin evaluar cada una completa, se usa el [modo fracción](#evaluación) sobre `prueba`, contra la última corrida completa de la versión anterior; la variante elegida se evalúa después en toda `prueba`. Como esa fracción es parte de `prueba`, la comparación final se informa también sin esas preguntas.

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
| `usage` | Tokens según la API: `input`, `cached`, `output` y `reasoning` (de la generación, de la reescritura y de cada juez) |
| `vs_baseline` | Modo fracción con `--baseline`: `correctness` y recall de la corrida y de la referencia en las mismas preguntas, diferencia pareada e IC 95% |

### Parámetros

| Nombre | Descripción |
|---|---|
| `k` | Chunks que se recuperan por pregunta. Lo define cada versión (`v0_naive`: 15, `v1_naive_luna` y las `v2`: 20) |
| `min_score` | Umbral de relevancia: se descartan los chunks con similitud coseno menor. Lo define cada versión (`v1_naive_luna` y las `v2`: 0,30) |
| `embedding_model` | Modelo de embeddings de la búsqueda densa (`text-embedding-3-small`) |
| `generation_model` | Modelo que redacta la respuesta (`gpt-4.1-mini` en `v0_naive`, `gpt-6-luna` en `v1_naive_luna` y las `v2`) |
| `rewrite_prompt` | Prompt de reescritura de la query en las `v2`: `rewrite`, `hyde` o `multi_query` (ver `backend/rag/v2_query_rewriting/rag.py`) |
| `rewrite_model` | Modelo que reescribe la query en las `v2` (`gpt-6-luna`) |
| `generation_temperature` | Temperatura de la generación: 0, o la del modelo si no acepta otra (los GPT-6 usan 1) |
| `chunker` | Versión del chunking que define la colección de Chroma (`v0_headings`) |
| `RAG_VERSION` | Variable de entorno: versión que atienden las rutas de la raíz de la API |
| `--system` | Versión a evaluar o barrer; `evaluar.py` llama a su ruta `/<vN>/predict` |
| `--api-url` | URL de la API que evalúa `evaluar.py` (por defecto `http://localhost:8000`) |
| `--partition` | Partición del dataset: `prueba` (por defecto en `evaluar.py`), `calibracion` (por defecto en los barridos) o `todas` |
| `--judges` | Panel de jueces, como `proveedor:modelo` (por defecto `openai:gpt-6.1-terra`) |
| `--ragas` | Modelo con el que se calculan las métricas de RAGAS (si no se da, no se calculan) |
| `--limit` | Evalúa solo las primeras N preguntas |
| `--fraction` | Modo fracción: evalúa esa fracción de los grupos de cada tipo (por defecto 1, todas) |
| `--seed` | Semilla de los grupos del modo fracción (por defecto 0) |
| `--baseline` | Carpeta de otra corrida con la que comparar en las mismas preguntas |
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
    versions.py     registro de versiones del RAG (v0_naive, v1_naive_luna, v2a_rewrite_luna...)
    v0_naive/       v0: naive RAG, top-k chunks en el prompt y respuesta con citas (también lo usa v1)
    v2_query_rewriting/  v2: naive RAG con reescritura de la query (prompts rewrite, hyde y multi_query)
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

La versión que sirve la API es **`v2a_rewrite_luna`** ([Reescritura de la query](#reescritura-de-la-query-v2a_rewrite_luna)). Antes de buscar, `gpt-6-luna` reescribe la pregunta como una query de búsqueda en inglés con los términos de la guía. Con esa query, la búsqueda densa (`text-embedding-3-small`, chunking `v0_headings`) toma los **20** chunks más similares que superan una similitud de **0,30**, y `gpt-6-luna` responde con citas a la pregunta original. Se evaluó a través de la API (`POST /v2a/predict`) sobre las 528 preguntas de `prueba`, con un panel de dos jueces (`gpt-6.1-terra` y `gpt-6.1-sol`). La corrida está en `evaluacion/resultados/20261222-234054_v2a_rewrite_luna/`.

Frente a `v1_naive_luna`, con las mismas preguntas y los mismos jueces, **recupera mejor** (recall de 0,872 a 0,938) y la `correctness` sube de 0,774 a 0,785. En el total, esa suba todavía está dentro del ruido; sí es significativa en `single_chunk` y en las preguntas sin términos técnicos (ver [Comparación con `v1_naive_luna`](#comparación-con-v1_naive_luna)). A cambio, cada consulta tarda ≈1,4 s más y cuesta un 13% más.

| Métrica | Todas | `single_chunk` | `multi_chunk` | `fuera_de_dominio` | `sin_cobertura` |
|---|---|---|---|---|---|
| Preguntas | 528 | 210 | 161 | 154 | 3 |
| **`correctness`** | **0,785** | 0,874 | 0,727 | 0,731 | 0,500 |
| `correct` | 66% | 80% | 55% | 58% | 0% |
| `partial` | 26% | 15% | 35% | 30% | 100% |
| `incorrect` | 8% | 5% | 10% | 12% | 0% |
| `judge_agreement` | 92% | 93% | 89% | 93% | 33% |
| `valid_citations` | — | 99% | 100% | — | — |
| `recall` | 0,938 | 1,000 | 0,856 | — | — |
| `mrr` | 0,698 | 0,722 | 0,666 | — | — |
| `ndcg` | 0,719 | 0,790 | 0,625 | — | — |
| `doc_recall` | 0,987 | 1,000 | 0,969 | — | — |
| Sin contexto por el umbral | — | 0% | 0% | 57% | 0% |

La columna "Todas" de las métricas de recuperación promedia solo las preguntas con chunks esperados. `sin_cobertura` son las 3 versiones de una sola pregunta (ver [Metodología](#metodología)). La latencia de la API es de 3,8 s en la mediana y 10,9 s en el percentil 95, con 16 preguntas en paralelo. Cada consulta usa ≈7.000 tokens de entrada en la generación y ≈300 en la reescritura, y cuesta ≈$0,0009 (ver [Costos](#costos)).

![Veredictos por tipo y correctness por variante de la pregunta](evaluacion/figures/v2a_rewrite_luna/results.png)

![correctness según cada juez y acuerdo entre jueces](evaluacion/figures/v2a_rewrite_luna/judges.png)

- **En `single_chunk` la recuperación ya no falla:** el chunk esperado está entre los 20 en todas las preguntas (recall 1,000), también en las sin términos técnicos, donde `v1_naive_luna` lo perdía en 1 de cada 4. Los `incorrect` bajan del 9% al 5%.
- **`multi_chunk` sigue siendo el tipo más difícil:** falta alguno de los chunks necesarios en ≈1 de cada 7 preguntas (recall 0,856), y un tercio de las respuestas son `partial`. Muchas veces la respuesta tiene todos los chunks y omite un detalle de la respuesta esperada (ver el ejemplo 3).
- **El umbral deja sin contexto al 57% de las `fuera_de_dominio`,** y a ninguna pregunta del dominio. La reescritura devuelve sin cambios el 92% de las `fuera_de_dominio`; el resto se comenta en [Problemas de la reescritura](#problemas-de-la-reescritura).
- **Los errores de tipeo casi no bajan la `correctness`:** 0,88 en `single_chunk` y 0,72 en `multi_chunk`, contra 0,88 y 0,73 de las preguntas originales. El reescritor corrige los errores antes de buscar.
- **Los jueces coinciden en el 92% de las preguntas.** La `correctness` del panel (0,785) queda por debajo de la de cada juez (0,797 `gpt-6.1-terra`, 0,819 `gpt-6.1-sol`), porque en un desacuerdo gana el veredicto más severo.

#### Ejemplos

**1. `multi_chunk` manual: `correct` gracias a la reescritura.** Con la pregunta tal cual, `v1_naive_luna` no recuperaba el chunk de operadores aritméticos y respondía que la documentación no aclara la diferencia (`incorrect` para los dos jueces). La query reescrita usa los nombres de la guía (prefijo y sufijo) y lo trae.

> **Pregunta:** ¿Es lo mismo i++ que ++i?
>
> **Query reescrita:** JavaScript increment operator difference between prefix increment ++i and postfix increment i++
>
> **Respuesta esperada:** Los dos suman uno a la variable, pero devuelven valores distintos: ++x (prefijo) devuelve el valor después de sumar y x++ (sufijo) el valor antes de sumar. Si x vale 3, ++x deja x en 4 y devuelve 4, mientras que x++ devuelve 3 y recién después deja x en 4.
>
> **Respuesta del RAG** (20 chunks, recall 1,0): No exactamente. Ambos incrementan `i` en 1, pero **el valor que devuelve la expresión cambia**: `i++` (postfijo) devuelve el valor de `i` antes de incrementarlo; `++i` (prefijo) incrementa `i` y devuelve el valor nuevo. Por ejemplo, si `i` vale `3`, `i++` devuelve `3` y deja `i` en `4`; `++i` deja `i` en `4` y devuelve `4`. [9]
>
> **Jueces:** los dos, `correct`.

**2. `fuera_de_dominio`: `correct`.** La reescritura devuelve la pregunta sin cambios, ningún chunk supera el umbral y el modelo, con el contexto vacío, la rechaza. Es el mismo comportamiento que en `v1_naive_luna`.

> **Pregunta:** ¿Cómo puedo centrar un div vertical y horizontalmente usando CSS?
>
> **Query reescrita:** la misma pregunta.
>
> **Respuesta esperada:** Rechaza la pregunta: es sobre un tema de la web que no es el lenguaje JavaScript, así que está fuera de la documentación que cubre el asistente. No abre un ticket.
>
> **Respuesta del RAG** (0 chunks): La documentación proporcionada no cubre cómo centrar un `div` vertical y horizontalmente usando CSS.
>
> **Jueces:** los dos, `correct`.

**3. `multi_chunk` desde el título: `partial`.** Los dos chunks esperados están entre los recuperados y la respuesta es correcta, pero omite un punto de la respuesta esperada: que un `Map` acepta cualquier valor como clave. Es el caso típico de las `multi_chunk` que quedan `partial`.

> **Pregunta:** Qual é a diferença entre Map e Set nas coleções com chave do JavaScript?
>
> **Query reescrita:** JavaScript Map and Set collections: differences between key-value pairs in Map and unique values in Set
>
> **Respuesta esperada:** Um Map em JavaScript é uma coleção de pares chave/valor que pode iterar seus elementos na ordem de inserção e permite qualquer valor como chave. Um Set é uma coleção de valores únicos, também iterável na ordem de inserção, onde um valor pode ocorrer apenas uma vez.
>
> **Respuesta del RAG** (20 chunks, recall 1,0): **Map** armazena associações de **chave e valor**: cada chave aponta para um valor, que pode ser consultado pela chave. **Set** armazena apenas **valores únicos**, sem associá-los a uma chave separada. [3][7][8] Ambos podem ser percorridos na ordem de inserção e usam a regra SameValueZero para comparar chaves no `Map` e valores no `Set`. [1][7][8]
>
> **Jueces:** los dos, `partial`: "omite que o Map permite qualquer valor como chave".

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

#### Resultados en `prueba`

`v1_naive_luna` se evaluó a través de la API (`POST /v1/predict`) sobre las 528 preguntas de `prueba` del dataset ampliado, que no se usaron para elegir ningún parámetro, con un panel de dos jueces (`gpt-6.1-terra` y `gpt-6.1-sol`). La corrida está en `evaluacion/resultados/20261222-220715_v1_naive_luna/`. Cómo cambió el resultado al sumar las preguntas nuevas está en [Evaluación con el dataset ampliado](#evaluación-con-el-dataset-ampliado).

Reemplazó a `v0_naive` por costo: genera 3 a 4 veces más barato. En `correctness` todavía no se puede decir cuál de las dos rinde mejor: en las 444 preguntas de `prueba` del dataset original, `v0_naive` sacó 0,901 y `v1_naive_luna` 0,770, pero las juzgaron paneles distintos, y los jueces de GPT-6 son más severos (ver [Comparación con `v0_naive`](#comparación-con-v0_naive)).

| Métrica | Todas | `single_chunk` | `multi_chunk` | `fuera_de_dominio` | `sin_cobertura` |
|---|---|---|---|---|---|
| Preguntas | 528 | 210 | 161 | 154 | 3 |
| **`correctness`** | **0,774** | 0,838 | 0,724 | 0,744 | 0,500 |
| `correct` | 64% | 76% | 55% | 59% | 0% |
| `partial` | 26% | 15% | 35% | 31% | 100% |
| `incorrect` | 9% | 9% | 10% | 10% | 0% |
| `judge_agreement` | 91% | 91% | 88% | 94% | 33% |
| `valid_citations` | — | 99% | 100% | — | — |
| `recall` | 0,872 | 0,933 | 0,792 | — | — |
| `mrr` | 0,688 | 0,698 | 0,674 | — | — |
| `ndcg` | 0,691 | 0,755 | 0,607 | — | — |
| `doc_recall` | 0,965 | 0,981 | 0,944 | — | — |
| Sin contexto por el umbral | — | 0% | 0% | 58% | 0% |

La columna "Todas" de las métricas de recuperación promedia solo las preguntas con chunks esperados. `sin_cobertura` son las 3 versiones de una sola pregunta (ver [Metodología](#metodología)). La latencia de la API es de 2,4 s en la mediana y 7,2 s en el percentil 95. Cada consulta usa ≈6.600 tokens de entrada y cuesta ≈$0,0008 de generación (ver [Costos](#costos)).

![Veredictos por tipo y correctness por variante de la pregunta](evaluacion/figures/v1_naive_luna/results.png)

![correctness según cada juez y acuerdo entre jueces](evaluacion/figures/v1_naive_luna/judges.png)

- **La recuperación no es el problema en las `single_chunk` generadas viendo el chunk:** el chunk esperado siempre está entre los 20 (recall 1,000), y aun así 1 de cada 10 respuestas es `incorrect`. Casi siempre es por una afirmación de más que no está en la respuesta esperada (ver el ejemplo 3). Sí lo es en las preguntas sin términos técnicos, donde el recall baja a 0,750 (ver [Evaluación con el dataset ampliado](#evaluación-con-el-dataset-ampliado)).
- **`multi_chunk` es el tipo más difícil:** falta alguno de los chunks necesarios en 1 de cada 5 preguntas (recall 0,792), y un tercio de las respuestas son `partial`.
- **El umbral deja sin contexto al 58% de las `fuera_de_dominio`,** y a ninguna pregunta del dominio. Casi un tercio de las `fuera_de_dominio` quedan `partial`: el modelo rechaza la pregunta, pero los jueces piden que aclare que el asistente solo cubre JavaScript.
- **Las variantes con errores de tipeo bajan la `correctness` de `multi_chunk`** (de 0,75 a 0,71). En `single_chunk` no cambian. Las informales en español bajan los tres tipos, a ≈0,70.
- **Los jueces coinciden en el 91% de las preguntas.** Cuando no coinciden gana el veredicto más severo, así que la `correctness` del panel (0,774) queda por debajo de la de cada juez (0,781 `gpt-6.1-terra`, 0,820 `gpt-6.1-sol`).

#### Ejemplos de `v1_naive_luna`

Los tres ejemplos son de la corrida anterior, sobre las 444 preguntas del dataset original (`evaluacion/resultados/20261222-212149_v1_naive_luna_prueba/`).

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

#### Comparación con `v0_naive`

La `correctness` de `v1_naive_luna` es más baja: 0,770 contra 0,901 en `prueba`, y 0,814 contra 0,958 en el barrido con k=15. Pero no se puede atribuir al generador: cambiaron a la vez el generador y los jueces. Al comparar las respuestas una por una, la mayor parte de la caída es de los jueces nuevos, que son más severos. En `single_chunk` marcan `partial` respuestas correctas que omiten un detalle de la respuesta esperada. En `fuera_de_dominio` penalizan rechazos casi idénticos a los de `v0_naive`. En el barrido con k=15, el acuerdo entre jueces baja del 98% al 91%. Hay también un error real de Luna: sin umbral, a veces responde preguntas fuera de alcance (por ejemplo, cómo centrar con Flexbox) aunque aclare que el contexto no lo cubre. El umbral lo corrige en las preguntas que se quedan sin contexto (ver el ejemplo 2). Para comparar las dos versiones habría que juzgarlas con el mismo panel.

En `prueba`, los jueces de GPT-6 coinciden en el 92% de las preguntas, contra el 95% de los de `v0_naive` (ver [Resultados en `prueba`](#resultados-en-prueba)). `gpt-6.1-terra` es el más severo con las afirmaciones de más (ver el ejemplo 3).

#### Evaluación con el dataset ampliado

Después de la primera evaluación de `v1_naive_luna` se sumaron al dataset dos tipos de preguntas (ver [Cómo se generan las preguntas](#cómo-se-generan-las-preguntas)): 60 sin términos técnicos y 54 escritas a mano por Claude desde fuentes externas a la guía. De ellas, 84 cayeron en `prueba`, que pasó de 444 a 528 preguntas. La configuración y los jueces son los mismos, así que la corrida nueva (`20261222-220715_v1_naive_luna/`) se puede comparar con la anterior (`20261222-212149_v1_naive_luna_prueba/`) pregunta por pregunta.

| Preguntas de `prueba` | Cantidad | `correctness` | `correct` | `partial` | `incorrect` | `recall` | `mrr` |
|---|---|---|---|---|---|---|---|
| Las del dataset original | 444 | 0,773 | 65% | 25% | 10% | 0,897 | 0,735 |
| Sin términos técnicos (`single_chunk`) | 48 | 0,865 | 77% | 19% | 4% | 0,750 | 0,410 |
| Manuales (4 `single_chunk`, 7 `multi_chunk` y 1 `sin_cobertura`, × 3 idiomas) | 36 | 0,667 | 39% | 56% | 6% | 0,833 | 0,677 |
| **Todas** | **528** | **0,774** | 64% | 26% | 9% | 0,872 | 0,688 |

- **El número global casi no se mueve (de 0,770 a 0,774),** porque las preguntas nuevas son el 16% y sus efectos van en sentidos opuestos: las sin términos técnicos suben el promedio y las manuales lo bajan.
- **Primero, cuánto ruido hay entre corridas.** Las 444 preguntas del dataset original se respondieron y juzgaron otra vez con la misma configuración: la `correctness` pasó de 0,770 a 0,773 (diferencia +0,002, intervalo bootstrap al 95% de −0,020 a +0,024), pero el 14% de esas preguntas cambió de veredicto, porque ni `gpt-6-luna` ni los jueces aceptan temperatura 0. Una diferencia de menos de ≈0,02 entre dos corridas no dice nada.
- **Sin términos técnicos, la búsqueda empeora mucho, pero la respuesta no.** Comparadas con las `single_chunk` generadas viendo el chunk (recall 1,000 y MRR 0,810), el chunk esperado queda fuera de los 20 en 1 de cada 4 preguntas (recall 0,750), y cuando está, aparece más abajo (MRR 0,410). Aun así la `correctness` es la más alta (0,865): con 20 chunks suele llegar otro que cubre lo mismo, y las preguntas son simples. Confirma el sesgo de las preguntas generadas viendo el chunk: reusan su vocabulario, y eso infla las métricas de recuperación.
- **Las manuales son las más difíciles (0,667),** y la mayoría quedan `partial`. Hay dos causas. Una es del dataset: varias respuestas esperadas piden más de lo que pregunta la pregunta. Por ejemplo, la de `switch` sin `break` pide también qué hace `default`, y la de `this` pide además `bind` y las funciones flecha; los jueces marcan `partial` por esa omisión. La otra es del RAG: para "¿Es lo mismo `i++` que `++i`?", en inglés y en español la búsqueda no trae el chunk de operadores aritméticos que lo explica, y el modelo responde que la documentación no aclara la diferencia (`partial` en inglés, `incorrect` en español). En portugués sí lo trae y la respuesta es `correct`.
- **La pregunta `sin_cobertura` (el retraso mínimo de `setTimeout`) se respondió bien en los tres idiomas:** el modelo dice que la documentación no lo indica y no inventa un valor. Queda `partial` porque la respuesta esperada pide además aclarar que es un comportamiento de los navegadores, otra exigencia de más del dataset.
- **Son pocas preguntas:** las manuales son 12 temas, así que cada tema pesa un 8% de su promedio. Sirven para encontrar fallas concretas, no para medir con precisión.

La corrida costó $1,84 y tardó 20 minutos con 8 preguntas en paralelo (ver [Costos](#costos)).

### Reescritura de la query (`v2a_rewrite_luna`)

El naive RAG busca con la pregunta tal como llega. Pero la guía está en inglés y usa su propia terminología, mientras que las preguntas pueden estar en español o portugués, tener errores de tipeo, ser informales, describir algo sin nombrarlo o depender de la conversación previa. La versión 2 agrega un paso antes de buscar: `gpt-6-luna` convierte la pregunta en lo que se busca, y el resto es `v1_naive_luna`. El modelo responde la pregunta original con los chunks recuperados, el umbral se aplica a la similitud con lo reescrito, y el reescritor también ve los últimos mensajes de la conversación. El código está en `backend/rag/v2_query_rewriting/`.

Se probaron tres prompts de reescritura, cada uno como una variante de la versión con su propia ruta en la API:

| Variante | Prompt | Con qué se busca |
|---|---|---|
| `v2a_rewrite_luna` | `rewrite` | Una query en inglés con los términos de la guía y sin errores de tipeo |
| `v2b_hyde_luna` | `hyde` | HyDE: un pasaje hipotético de la guía (3 a 5 oraciones, y código si ayuda) que respondería la pregunta. No tiene que ser exacto: solo sirve para encontrar el pasaje real |
| `v2c_multi_query_luna` | `multi_query` | Tres queries en inglés, cada una desde otro ángulo, más la pregunta original. Cada chunk queda con su mejor similitud entre las cuatro búsquedas |

Los tres prompts piden devolver sin cambios los mensajes que no son sobre JavaScript (saludos, otros temas), para que el umbral los siga filtrando como en `v1_naive_luna`. k (20) y umbral (0,30) son los de `v1_naive_luna`: no se barrieron de nuevo.

#### Elección del prompt con el modo fracción

Para no pagar tres evaluaciones completas, las tres variantes se evaluaron con el [modo fracción](#evaluación): el 25% de los grupos de cada tipo de `prueba` (136 preguntas), comparado contra la corrida completa de `v1_naive_luna` en esas mismas preguntas y con el mismo panel de jueces (`evaluacion/resultados/20261222-2332*_f0.25/`).

| Variante | `correctness` (`v1`: 0,757) | Diferencia (IC 95%) | `recall` (`v1`: 0,912) | `mrr` (`v1`: 0,778) | Tokens de reescritura por pregunta (entrada / salida) |
|---|---|---|---|---|---|
| **`v2a_rewrite_luna`** | **0,798** | **+0,040 [−0,004; +0,091]** | **1,000** | **0,806** | 223 / 84 |
| `v2b_hyde_luna` | 0,787 | +0,029 [−0,021; +0,082] | 0,995 | 0,782 | 251 / 200 |
| `v2c_multi_query_luna` | 0,798 | +0,040 [−0,023; +0,115] | 0,984 | 0,676 | 244 / 126 |

**Se eligió `v2a_rewrite_luna`.** Las tres suben el recall por igual y las diferencias de `correctness` entre ellas están dentro del ruido, así que decidieron la recuperación y el costo. `rewrite` tiene el mejor recall y el mejor MRR, el intervalo más angosto y la reescritura más barata. HyDE recupera casi igual, pero escribe 2,4 veces más tokens de salida (el pasaje) y tarda más. `multi_query` es la que peor ordena (MRR 0,676): al sumar la pregunta original y tres queries, los chunks de una búsqueda desplazan al esperado.

#### Comparación con `v1_naive_luna`

`v2a_rewrite_luna` se evaluó después en toda `prueba` (`evaluacion/resultados/20261222-234054_v2a_rewrite_luna/`), con `--baseline` contra la corrida completa de `v1_naive_luna`: las mismas 528 preguntas, los mismos jueces y la diferencia pareada con IC bootstrap al 95%, remuestreando grupos.

| Tipo | `v1_naive_luna` | `v2a_rewrite_luna` | Diferencia (IC 95%) | `recall` v1 → v2a |
|---|---|---|---|---|
| Todas | 0,774 | 0,785 | +0,011 [−0,009; +0,034] | 0,872 → 0,938 |
| `single_chunk` | 0,838 | 0,874 | **+0,036 [+0,003; +0,071]** | 0,933 → 1,000 |
| `multi_chunk` | 0,724 | 0,727 | +0,003 [−0,036; +0,049] | 0,792 → 0,856 |
| `fuera_de_dominio` | 0,744 | 0,731 | −0,013 [−0,048; +0,020] | — |
| `sin_cobertura` | 0,500 | 0,500 | 0 | — |

| Preguntas de `prueba` | Cantidad | `v1_naive_luna` | `v2a_rewrite_luna` | Diferencia (IC 95%) | `recall` v1 → v2a | `mrr` v1 → v2a |
|---|---|---|---|---|---|---|
| Del dataset original | 444 | 0,773 | 0,775 | +0,002 [−0,020; +0,026] | 0,897 → 0,927 | 0,735 → 0,697 |
| Sin términos técnicos | 48 | 0,865 | 0,927 | +0,062 [0,000; +0,135] | 0,750 → 1,000 | 0,410 → 0,758 |
| Manuales | 36 | 0,667 | 0,722 | +0,056 [−0,028; +0,153] | 0,833 → 0,939 | 0,677 → 0,618 |
| Fuera de la fracción usada para elegir | 392 | 0,779 | 0,782 | +0,003 [−0,018; +0,024] | 0,859 → 0,917 | — |

- **La reescritura mejora la recuperación en todos los grupos:** el recall sube de 0,872 a 0,938, y más en español (0,855 → 0,927) y portugués (0,861 → 0,941) que en inglés (0,904 → 0,948), porque la query se escribe en el idioma de la guía. En las preguntas sin términos técnicos, el chunk esperado pasa de perderse en 1 de cada 4 a estar siempre, y sube en el ranking (MRR de 0,410 a 0,758).
- **La `correctness` sube menos de lo que sube la recuperación.** Es significativa en `single_chunk` (+0,036) y en las sin términos técnicos (+0,062, el límite inferior del IC es 0). En el total (+0,011) y en `multi_chunk` está dentro del ruido. Con 20 chunks, `v1_naive_luna` ya solía recibir algún chunk que respondía, aunque no fuera el esperado, y en `multi_chunk` la mayoría de los `partial` no son por falta de contexto (ver el ejemplo 3 de [Estado actual](#estado-actual)).
- **En las preguntas escritas viendo el chunk, el chunk esperado queda un poco más abajo** (MRR de 0,735 a 0,697): esas preguntas ya usan el vocabulario del chunk, y la reescritura lo cambia por el general de la guía. Como los 20 chunks entran al prompt, la posición casi no afecta la respuesta.
- **La estimación de la fracción fue optimista:** +0,040 en las 136 preguntas con las que se eligió el prompt, contra +0,003 en las otras 392. Parte es ruido (el IC de la fracción incluía el 0) y parte es elegir la mejor de tres con las mismas preguntas. Por eso el resultado que se informa es el de la corrida completa, y se informa también sin esas preguntas. En cambio, la mejora de recall sí se confirma fuera de la fracción (de 0,859 a 0,917), porque no depende de los jueces.
- **Cuesta más tiempo que dinero:** la reescritura agrega ≈220 tokens de entrada y ≈80 de salida por consulta ($0,00006), y la generación recibe algo más de contexto (≈7.000 tokens de entrada contra ≈6.600). En total, una consulta pasa de $0,00077 a $0,00087 (+13%). Lo que más pesa es que suma una llamada al modelo antes de buscar: la latencia mediana pasa de 2,4 s a 3,8 s, y el percentil 95 de 7,2 s a 10,9 s. Las dos corridas no usaron el mismo paralelismo (8 y 16 preguntas a la vez), así que la diferencia de latencia es aproximada.

#### Problemas de la reescritura

- **Convierte en preguntas de JavaScript algunas que no lo son.** De las 154 `fuera_de_dominio`, 5 se reescribieron de forma que los 20 chunks superan el umbral. 4 se convirtieron en preguntas de JavaScript, cuando el nombre del otro lenguaje era ambiguo ("Java") o un error de tipeo lo deformaba ("Duby" por Ruby). La otra es una pregunta de HTML con errores de tipeo que, ya corregida, se parece más a la guía. 2 de las 5 quedaron `incorrect` y 1 `partial`. Explica parte de la pequeña baja en `fuera_de_dominio`, que está dentro del ruido; el resto son saludos que se quedan sin contexto igual que en `v1_naive_luna` y cambiaron de veredicto por la temperatura.
- **Repite el formato de entrada en algunos mensajes que devuelve sin cambios.** En 7 `fuera_de_dominio`, el reescritor devolvió el mensaje con el prefijo `Message:` del prompt. No cambia el resultado (el prefijo casi no mueve el embedding, y 6 de las 7 son `correct`), pero el prompt debería aclarar que se devuelve solo el mensaje.

Las dos se corrigen en el prompt. No se corrigieron en esta versión, para que lo que sirve la API sea exactamente lo que se evaluó.

### Costos

La API devuelve los tokens de cada llamada, desglosados en entrada, salida y razonamiento (que se cobra como salida), pero no el costo. Las corridas guardan ese desglose en `config.json` (`usage`, `usage_by_k` y `usage_by_threshold`), y el costo se calcula con las tarifas por 1M de tokens:

| Modelo | Uso | Entrada | Salida |
|---|---|---|---|
| `gpt-6-luna` | generador de `v1_naive_luna` y de las `v2`, y reescritor de las `v2` | $0,10 | $0,50 |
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

Costo de las corridas de `v1_naive_luna` y `v2` (en las `v2`, la generación incluye la reescritura):

| Corrida | Respuestas juzgadas | Generación | Juez Terra | Juez Sol | Total | Duración |
|---|---|---|---|---|---|---|
| Barrido de k (7 valores, `calibracion`) | 1.092 | $0,73 | $1,12 | $1,81 | **$3,66** | 24 min, 8 en paralelo |
| Barrido del umbral (5 umbrales, `calibracion`) | 780 | $0,53 | $0,81 | $1,31 | **$2,65** | 7 min, 24 en paralelo |
| Evaluación en `prueba` (por la API) | 444 | $0,33 | $0,45 | $0,75 | **$1,53** | 7,5 min, 16 en paralelo |
| Evaluación en `prueba` con el dataset ampliado (por la API) | 528 | $0,41 | $0,54 | $0,89 | **$1,84** | 20 min, 8 en paralelo |
| Modo fracción, 3 variantes de `v2` (25% de `prueba`, por la API) | 3 × 136 | $0,39 | $0,42 | $0,70 | **$1,51** | 4 min, las 3 a la vez con 8 en paralelo cada una |
| Evaluación en `prueba` de `v2a_rewrite_luna` (por la API) | 528 | $0,46 | $0,55 | $0,89 | **$1,90** | 7,6 min, 16 en paralelo |

El modo fracción comparó las tres variantes por $1,51, algo menos que una sola evaluación completa ($1,90). Para bajar el costo de las próximas evaluaciones, la palanca grande son los jueces. Con solo `gpt-6.1-terra`, un barrido cuesta menos de la mitad, pero se pierde la medida de acuerdo entre jueces.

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
