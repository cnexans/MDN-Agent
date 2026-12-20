PYTHON ?= .venv/bin/python

.PHONY: install test rag generate-eval eval dev-ui

install:            ## crea el entorno virtual e instala dependencias
	test -d .venv || python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt pytest

test:               ## corre los tests unitarios
	$(PYTHON) -m pytest tests -q

# Pipeline RAG: chunks + ingesta en Chroma. Las opciones del CLI se pasan con ARGS.
#
#   make rag                                        # todos los pasos: chunks + ingesta
#   make rag ARGS="--dry-run"                       # solo métricas: no escribe nada ni llama a la API
#   make rag ARGS="--step chunk"                    # solo genera data/chunks/chunks.csv
#   make rag ARGS="--step ingest"                   # solo carga Chroma a partir del CSV
#   make rag ARGS="--step chunk --tags h2"          # chunks cortando solo por h2
#   make rag ARGS="--step ingest --batch-size 50"   # lotes más chicos al modelo de embeddings
#   make rag ARGS="--embedding-model openai"        # modelo de embeddings (ver EMBEDDING_MODELS)
#   make rag ARGS="--csv otro.csv --chroma-dir otra_db --collection prueba"
#   make rag ARGS="--pattern './files/**/*.md'"     # todo MDN (por defecto: la JavaScript Guide)
#   make rag ARGS="--help"                          # todas las opciones
#
# Para guardar el log en un archivo (los logs salen por stderr):
#   mkdir -p logs && make rag 2>&1 | tee logs/rag.log
rag:
	$(PYTHON) -m backend.rag.main $(ARGS)

# Preguntas de evaluación: single_chunk, multi_chunk, distractoras (fuera_de_dominio) y variantes con errores (typos).
# Escribe evaluacion/generado/*.jsonl y arma evaluacion/dataset.json (sumando evaluacion/fijas.json si existe).
#
#   make generate-eval                                # todo, en en/es/pt: 20 single + 10 multi + 5 distractoras por categoría, + 2 typos c/u
#   make generate-eval ARGS="--dry-run"               # qué chunks y pares usaría, sin llamar al LLM
#   make generate-eval ARGS="--tipos single --n-single 40"
#   make generate-eval ARGS="--tipos multi --n-multi 15 --seed 7"
#   make generate-eval ARGS="--calibracion 0.5"       # fracción de preguntas para calibración
#   make generate-eval ARGS="--idiomas es pt"         # solo español y portugués
#   make generate-eval ARGS="--tipos distractoras --n-distractoras 10 --categorias saludos offtopic"
#   make generate-eval ARGS="--tipos typos --variantes-typo 3 --tasa-typo 0.1"   # solo variantes, sin LLM
#   make generate-eval ARGS="--help"                  # todas las opciones
generate-eval:
	$(PYTHON) -m evaluacion.generacion.main $(ARGS)

# Evaluación del RAG sobre evaluacion/dataset.json. Guarda cada corrida en evaluacion/resultados/<fecha>_<nombre>/.
#
#   make eval                                         # partición prueba, k=5
#   make eval ARGS="--limit 20"                       # prueba rápida
#   make eval ARGS="--particion todas --k 10 --nombre naive_k10"
#   make eval ARGS="--help"                           # todas las opciones
eval:
	$(PYTHON) -m evaluacion.evaluar $(ARGS)

# UI de desarrollo (Streamlit): pregunta, respuesta, chunks recuperados con puntaje y prompt.
dev-ui:
	PYTHONPATH=. $(PYTHON) -m streamlit run frontend/dev_ui.py --browser.gatherUsageStats false $(ARGS)
