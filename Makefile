PYTHON ?= .venv/bin/python

.PHONY: install test rag generate-eval eval sweep threshold-sweep plots dev-ui corpus-ui eval-ui label-ui api start

install:            ## crea el entorno virtual e instala dependencias
	test -d .venv || python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt pytest

test:               ## corre los tests unitarios
	$(PYTHON) -m pytest tests -q

# Pipeline RAG: chunks + ingesta en Chroma. Las opciones del CLI se pasan con ARGS.
#
#   make rag                                        # todos los pasos: chunks + ingesta
#   make rag ARGS="--dry-run"                       # solo métricas: no escribe nada ni llama a la API
#   make rag ARGS="--step chunk"                    # solo genera data/chunks/<chunker>/chunks.csv
#   make rag ARGS="--step ingest"                   # solo carga Chroma a partir del CSV
#   make rag ARGS="--chunker v0_headings"           # versión del chunking (ver backend/rag/chunking/versions.py)
#   make rag ARGS="--step ingest --batch-size 50"   # lotes más chicos al modelo de embeddings
#   make rag ARGS="--embedding-model openai"        # modelo de embeddings (ver EMBEDDING_MODELS)
#   make rag ARGS="--csv otro.csv --chroma-dir otra_db --collection prueba"
#   make rag ARGS="--pattern './files/**/*.md'"     # todo MDN (por defecto: la JavaScript Guide)
#   make rag ARGS="--help"                          # todas las opciones
#
# Para guardar el log en un archivo (los logs salen por stderr):
#   mkdir -p logs && make rag 2>&1 | tee logs/rag.log
rag:
	$(PYTHON) -m backend.rag.ingestion.main $(ARGS)

# Preguntas de evaluación: single_chunk, multi_chunk, distractoras (fuera_de_dominio) y variantes con errores (typos).
# Escribe evaluacion/generated/*.jsonl y arma evaluacion/dataset.json (sumando las preguntas escritas a mano de
# evaluacion/manual_questions.jsonl, que se validan contra los chunks).
#
#   make generate-eval                                # todo, en en/es/pt: 20 single + 10 multi + 5 distractoras por categoría, + 2 typos c/u
#   make generate-eval ARGS="--dry-run"               # qué chunks y pares usaría, sin llamar al LLM
#   make generate-eval ARGS="--types single --n-single 40"
#   make generate-eval ARGS="--types multi --n-multi 15 --seed 7"
#   make generate-eval ARGS="--calibration-share 0.5" # fracción de preguntas para calibración
#   make generate-eval ARGS="--languages es pt"       # solo español y portugués
#   make generate-eval ARGS="--types distractors --n-distractors 10 --categories saludos offtopic"
#   make generate-eval ARGS="--types informal"         # solo variantes informales en español
#   make generate-eval ARGS="--types plain --n-plain 20"   # suma preguntas sin términos técnicos (sin variantes)
#   make generate-eval ARGS="--types manual"           # solo rearma el dataset tras editar las preguntas manuales
#   make generate-eval ARGS="--types typos --typo-variants 3 --typo-rate 0.1"   # solo variantes, sin LLM
#   make generate-eval ARGS="--help"                  # todas las opciones
generate-eval:
	$(PYTHON) -m evaluacion.generation.main $(ARGS)

# Evaluación del RAG a través de la API (levantarla antes con make api o make start) sobre
# evaluacion/dataset.json. Guarda cada corrida en evaluacion/resultados/<fecha>_<nombre>/.
#
#   make eval                                         # partición prueba, versión por defecto
#   make eval ARGS="--system v0_naive"                # otra versión: POST /v0/predict
#   make eval ARGS="--limit 20"                       # prueba rápida
#   make eval ARGS="--judges openai:gpt-6.1-terra openai:gpt-6.1-sol bedrock:global.anthropic.claude-sonnet-4-6"   # panel de jueces
#   make eval ARGS="--ragas openai:gpt-6.1-terra"     # suma las métricas de RAGAS
#   make eval ARGS="--system v2a_rewrite_luna --fraction 0.25 --baseline evaluacion/resultados/<corrida>"
#                                                     # modo fracción: 25% de los grupos de cada tipo, comparado
#                                                     # contra otra corrida en las mismas preguntas
#   make eval ARGS="--help"                           # todas las opciones
eval:
	$(PYTHON) -m evaluacion.evaluar $(ARGS)

# Barrido de top-k sobre la partición calibracion: recuperación para varios k (sin LLM) y respuestas
# juzgadas para algunos; elige el k óptimo y escribe report.md en evaluacion/resultados/<fecha>_sweep_<sistema>/.
#
#   make sweep                                        # versión por defecto, ks 1..30, respuestas con k 3 5 8 10 15 20 30
#   make sweep ARGS="--answer-ks"                     # solo recuperación
#   make sweep ARGS="--system v0_naive --ks 1 5 10 20 --answer-ks 5 10"
sweep:
	$(PYTHON) -m evaluacion.topk_sweep $(ARGS)

# Barrido del umbral de relevancia (similitud mínima de un chunk para entrar al contexto) sobre calibracion;
# escribe report.md en evaluacion/resultados/<fecha>_threshold_<sistema>/.
#
#   make threshold-sweep ARGS="--k 20 --workers 24"
#   make threshold-sweep ARGS="--answer-thresholds"   # solo la etapa sin LLM
threshold-sweep:
	$(PYTHON) -m evaluacion.threshold_sweep $(ARGS)

# Gráficos (PNG en evaluacion/figures/) a partir de los barridos y corridas ya guardados; no llama a modelos.
#
#   make plots                                        # versión por defecto, resultados sobre el dataset actual
#   make plots ARGS="--system v1_naive_luna --out evaluacion/figures/v1_naive_luna"
#   make plots ARGS="--compare evaluacion/resultados/<k5> evaluacion/resultados/<k15>"
plots:
	$(PYTHON) -m evaluacion.plots $(ARGS)

# UI de desarrollo (Streamlit, :8502): pregunta, respuesta, chunks recuperados con puntaje y prompt.
dev-ui:
	PYTHONPATH=. $(PYTHON) -m streamlit run frontend/dev_ui.py --server.port 8502 --browser.gatherUsageStats false $(ARGS)

# Explorador del corpus de MDN y de los chunks de cada versión del chunking (Streamlit, :8503).
corpus-ui:
	PYTHONPATH=. $(PYTHON) -m streamlit run frontend/corpus_ui.py --server.port 8503 --browser.gatherUsageStats false $(ARGS)

# Explorador del dataset de evaluación (Streamlit, :8504).
eval-ui:
	PYTHONPATH=. $(PYTHON) -m streamlit run frontend/eval_ui.py --server.port 8504 --browser.gatherUsageStats false $(ARGS)

# Etiquetado manual de respuestas de una corrida, para validar a los jueces (Streamlit, :8505).
label-ui:
	PYTHONPATH=. $(PYTHON) -m streamlit run frontend/label_ui.py --server.port 8505 --browser.gatherUsageStats false $(ARGS)

# API (FastAPI) con POST /predict y GET /health; documentación en http://localhost:8000/docs
api:
	$(PYTHON) -m uvicorn backend.api.main:app --port 8000 $(ARGS)

# Backend (API :8000) + frontend de chat (Streamlit :8501), juntos. Ctrl+C apaga los dos.
start:
	PYTHON=$(PYTHON) ./start.sh
