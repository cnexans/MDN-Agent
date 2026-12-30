"""Esquema y conexión de tickets.db. La API crea la base al arrancar si no existe.

Tablas:
    tickets   la tabla mínima de la consigna del TP (nombres de columnas y estados tal como los pide), más
              thread_id (el hilo desde el que se abrió, si hay) y trace_id (el pedido que lo creó)
    threads   hilos de conversación del chat: uno por conversación, con su usuario dueño
    messages  los mensajes de cada hilo, con el trace_id y el estado de cada respuesta (chunks recuperados,
              queries, tokens) para poder depurar la conversación
    requests  el registro de pedidos: una fila por POST /predict (también los de la evaluación), con su latencia
              total y por etapa, los tokens y el costo estimado (ver backend/db/request_log.py)

La evaluación no guarda hilos: sus conversaciones viven en el dataset.
"""
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS threads (
    id          TEXT PRIMARY KEY,
    user        TEXT NOT NULL,
    title       TEXT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS threads_user ON threads (user, updated_at);

CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id   TEXT NOT NULL REFERENCES threads (id),
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content     TEXT NOT NULL,
    trace_id    TEXT,
    state       TEXT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS messages_thread ON messages (thread_id, id);

CREATE TABLE IF NOT EXISTS tickets (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    usuario             TEXT NOT NULL,
    pregunta            TEXT NOT NULL,
    contexto_recuperado TEXT NOT NULL DEFAULT '[]',
    estado              TEXT NOT NULL DEFAULT 'abierto' CHECK (estado IN ('abierto', 'escalado', 'resuelto')),
    motivo_escalamiento TEXT,
    clave_idempotencia  TEXT NOT NULL UNIQUE,
    fecha_creacion      TEXT NOT NULL DEFAULT (datetime('now')),
    thread_id           TEXT REFERENCES threads (id),
    trace_id            TEXT
);
CREATE INDEX IF NOT EXISTS tickets_user ON tickets (usuario, id);

CREATE TABLE IF NOT EXISTS requests (
    trace_id       TEXT PRIMARY KEY,
    created_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now')),
    client         TEXT NOT NULL,
    user           TEXT NOT NULL,
    version        TEXT NOT NULL,
    thread_id      TEXT,
    route          TEXT,
    status         TEXT NOT NULL CHECK (status IN ('ok', 'error')),
    error          TEXT,
    latency_ms     REAL NOT NULL,
    stage_ms       TEXT NOT NULL DEFAULT '{}',
    usage          TEXT NOT NULL DEFAULT '{}',
    input_tokens   INTEGER NOT NULL DEFAULT 0,
    output_tokens  INTEGER NOT NULL DEFAULT 0,
    cost_usd       REAL
);
CREATE INDEX IF NOT EXISTS requests_created ON requests (created_at);
"""


def connect(path: str) -> sqlite3.Connection:
    """Abre una conexión nueva (una por operación: la API atiende pedidos en varios hilos)."""
    con = sqlite3.connect(path, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA foreign_keys = ON')
    return con


@contextmanager
def transaction(path: str, immediate: bool = False) -> Iterator[sqlite3.Connection]:
    """Una conexión dentro de una transacción: commit al salir, rollback si hay una excepción, y se cierra.

    Args:
        path: ruta de la base.
        immediate: tomar el lock de escritura al empezar (BEGIN IMMEDIATE), para leer y modificar sin que otro
            pedido cambie la fila entre medio.
    """
    con = connect(path)
    con.isolation_level = None      # las transacciones se manejan a mano
    try:
        con.execute('BEGIN IMMEDIATE' if immediate else 'BEGIN')
        yield con
        con.execute('COMMIT')
    except BaseException:
        con.execute('ROLLBACK')
        raise
    finally:
        con.close()


def init_db(path: str) -> None:
    """Crea la carpeta, la base y las tablas si no existen."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = connect(path)
    try:
        con.executescript(SCHEMA)
    finally:
        con.close()
