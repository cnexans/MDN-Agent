PYTHON ?= .venv/bin/python

.PHONY: install test rag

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
#   make rag ARGS="--help"                          # todas las opciones
#
# Para guardar el log en un archivo (los logs salen por stderr):
#   mkdir -p logs && make rag 2>&1 | tee logs/rag.log
rag:
	$(PYTHON) -m backend.rag.main $(ARGS)
