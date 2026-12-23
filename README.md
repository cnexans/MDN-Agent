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

`make sweep` (`evaluacion/topk_sweep.py`) mide la recuperación para k de 1 a 30 y, para k = 3, 5, 8, 10, 15, 20 y 30, genera y juzga las respuestas. Corre sobre `calibracion` y elige el k más chico cuya corrección media queda a menos de 0,01 de la mejor. La versión se elige con `--system`. Los gráficos se generan con `make plots`. Esta sección y las tres siguientes son de `v0_naive`; los resultados de `v1_naive_luna` están en [v1_naive_luna: modelos GPT-6](#v1_naive_luna-modelos-gpt-6).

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

### v1_naive_luna: modelos GPT-6

`v1_naive_luna` es el mismo naive RAG con `gpt-6-luna` como generador, juzgado por un panel de dos jueces más nuevos: `gpt-6.1-terra` y `gpt-6.1-sol`. Estos modelos no aceptan `temperature=0` y corren con temperatura 1, así que las respuestas y los veredictos varían entre corridas.

**Barrido de top-k** (`calibracion`, `evaluacion/resultados/20261222-202217_sweep_v1_naive_luna/`):

| k | 3 | 5 | 8 | 10 | 15 | 20 | 30 |
|---|---|---|---|---|---|---|---|
| Corrección | 0,760 | 0,782 | 0,804 | 0,801 | 0,814 | **0,837** | 0,830 |

El k elegido es **20**. La mejora con k viene casi toda de `multi_chunk`, que pasa de 0,57 con k=3 a 0,98 con k=20. `single_chunk` y `fuera_de_dominio` se mueven entre 0,74 y 0,83 sin una tendencia clara.

![Corrección según k para v1_naive_luna](evaluacion/figures/v1_naive_luna/correctness_at_k.png)

**Barrido del umbral de relevancia** (`make threshold-sweep`, `evaluacion/threshold_sweep.py`, con k=20 en `calibracion`, `evaluacion/resultados/20261222-202916_threshold_v1_naive_luna/`). Con un umbral, los chunks con similitud coseno menor se descartan; si no queda ninguno, el modelo recibe el contexto vacío y debe decir que la documentación no cubre la pregunta. El barrido tiene dos etapas: una sin LLM, que mide cuántas preguntas se quedan sin contexto, y otra que genera y juzga las respuestas.

| Umbral | Fuera de dominio sin contexto | Del dominio sin contexto | Recall | Corrección |
|---|---|---|---|---|
| 0 (sin umbral) | 0% | 0% | 0,964 | 0,824 |
| 0,30 | 61% | 0% | 0,964 | **0,846** |
| 0,35 | 78% | 0% | 0,964 | 0,827 |
| 0,40 | 87% | 0,9% | 0,936 | 0,840 |
| 0,45 | 96% | 11% | 0,786 | 0,753 |

![Similitud del primer chunk y corrección según el umbral](evaluacion/figures/v1_naive_luna/threshold.png)

El primer chunk de las preguntas del dominio tiene similitud de 0,386 o más; el de las `fuera_de_dominio` es casi siempre menor (mediana 0,28), salvo las de otros lenguajes de programación (≈0,43). El umbral elegido es **0,30**, pero las diferencias de corrección entre 0 y 0,40 están dentro del ruido. Con 0 y con 0,30, las preguntas del dominio reciben casi el mismo contexto, y aun así `single_chunk` da 0,788 y 0,838. Esa diferencia sale de la temperatura 1, no del umbral. Lo que sí se ve es que por encima de 0,40 el umbral corta contexto útil: con 0,45, el 11% de las preguntas del dominio se queda sin chunks y la corrección cae a 0,753.

El umbral casi no cambia la corrección de `fuera_de_dominio` (de 0,80 a 0,84). Los jueces penalizan los rechazos que no aclaran que el asistente solo cubre JavaScript, con o sin contexto. Su ventaja es de costo: con 0,30 la generación usa un 24% menos de tokens (1,06M contra 1,39M) y evita que el modelo responda con chunks que no tienen nada que ver.

**Comparación con `v0_naive`.** La corrección es más baja que la de `v0_naive` (0,814 contra 0,958 con k=15), pero no se puede atribuir al generador: cambiaron a la vez el generador y los jueces. Al comparar las respuestas una por una, la mayor parte de la caída es de los jueces nuevos, que son más severos. En `single_chunk` marcan `partial` respuestas correctas que omiten un detalle de la respuesta esperada. En `fuera_de_dominio` penalizan rechazos casi idénticos a los de `v0_naive`. El acuerdo entre jueces baja del 98% al 91%. Hay también un error real de Luna: a veces responde preguntas fuera de alcance (por ejemplo, cómo centrar con Flexbox) aunque aclare que el contexto no lo cubre. Para comparar las dos versiones habría que juzgarlas con el mismo panel.

### Costos

La API devuelve los tokens de cada llamada, desglosados en entrada, salida y razonamiento (que se cobra como salida), pero no el costo. Los barridos guardan ese desglose en `config.json` (`usage_by_k` y `usage_by_threshold`), y el costo se calcula con las tarifas por 1M de tokens:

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

- **Una consulta en producción** solo genera (los jueces son de la evaluación): ≈ $0,001 con k=20. El costo crece casi lineal con k, porque la entrada es el contexto: 220K tokens de entrada con k=3 contra 2M con k=30, en 156 preguntas. Con `gpt-4.1-mini`, los mismos tokens costarían ≈ $0,0038, cuatro veces más.
- **En la evaluación, los jueces son el 72% del costo por pregunta con k=20, y el 80% del barrido de top-k completo.** Cada juez lee un prompt corto (≈430 tokens), pero sus tarifas son 10 a 20 veces las de Luna. `gpt-6.1-sol` solo es la mitad del costo total.
- **El umbral abarata la generación:** con 0,30, la generación usa un 24% menos de tokens en `calibracion`. Casi todo el ahorro sale de `fuera_de_dominio`, que deja de mandar 20 chunks inútiles.

Costo de los barridos de `v1_naive_luna`, en 156 preguntas de `calibracion`:

| Barrido | Respuestas juzgadas | Generación | Juez Terra | Juez Sol | Total | Duración |
|---|---|---|---|---|---|---|
| Top-k (7 valores de k) | 1.092 | $0,73 | $1,12 | $1,81 | **$3,66** | 24 min, 8 en paralelo |
| Umbral (5 umbrales, k=20) | 780 | $0,53 | $0,81 | $1,31 | **$2,65** | 7 min, 24 en paralelo |

Para bajar el costo de las próximas evaluaciones, la palanca grande son los jueces. Con solo `gpt-6.1-terra`, un barrido cuesta menos de la mitad, pero se pierde la medida de acuerdo entre jueces.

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
- Con 156 preguntas de calibración, las diferencias entre k vecinos (≈0,01) están dentro del ruido. Con `v1_naive_luna`, que corre con temperatura 1, el ruido es mayor (≈0,05 en `single_chunk`).
- La corrida baseline `20261220-004247_naive_k5/` es sobre el dataset anterior (450 preguntas) y no es comparable con estas.
