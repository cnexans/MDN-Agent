"""Registro de pedidos en tickets.db (tabla requests): una fila por POST /predict, para el análisis de costos y
latencia del informe (ver backend/db/requests_report.py).

Cada fila tiene el trace_id (el mismo de los logs), el cliente, el usuario, la versión, la ruta del agente, el
estado ('ok' o 'error', con el tipo de error), la latencia total y por etapa (JSON: nodo del grafo o paso del
RAG -> ms), los tokens por paso (JSON, como state.usage / state.agent.usage, más embeddings), los tokens totales
de entrada y salida y el costo estimado (None si algún modelo no tiene tarifa). Sin prompts ni respuestas.
"""
import json

from backend.db.database import connect, transaction

COLUMNS = ('trace_id', 'client', 'user', 'version', 'thread_id', 'route', 'status', 'error', 'latency_ms',
           'stage_ms', 'usage', 'input_tokens', 'output_tokens', 'cost_usd')
JSON_COLUMNS = ('stage_ms', 'usage')


def save_request(db: str, **row) -> None:
    """Guarda un pedido.

    Args:
        db: ruta de tickets.db.
        **row: las columnas de COLUMNS (las que falten quedan en su valor por defecto); stage_ms y usage, como dict.
    """
    values = {key: (json.dumps(value, ensure_ascii=False) if key in JSON_COLUMNS else value)
              for key, value in row.items() if key in COLUMNS}
    with transaction(db) as con:
        con.execute(f'INSERT INTO requests ({", ".join(values)}) VALUES ({", ".join("?" * len(values))})',
                    tuple(values.values()))


def load_requests(db: str, version: str | None = None, client: str | None = None,
                  since: str | None = None) -> list[dict]:
    """Los pedidos registrados, del más viejo al más nuevo, con stage_ms y usage como dict.

    Args:
        db: ruta de tickets.db.
        version: solo los de esa versión.
        client: solo los de ese cliente.
        since: solo los desde esa fecha (UTC, 'YYYY-MM-DD' o 'YYYY-MM-DD HH:MM:SS').
    """
    where, params = [], []
    for column, value, op in (('version', version, '='), ('client', client, '='), ('created_at', since, '>=')):
        if value:
            where.append(f'{column} {op} ?')
            params.append(value)
    con = connect(db)
    try:
        rows = con.execute('SELECT * FROM requests' + (f' WHERE {" AND ".join(where)}' if where else '')
                           + ' ORDER BY created_at, rowid', params).fetchall()
    finally:
        con.close()
    return [{**dict(r), **{key: json.loads(r[key]) for key in JSON_COLUMNS}} for r in rows]
