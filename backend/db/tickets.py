"""Tickets de soporte en tickets.db, con las reglas de la consigna del TP.

Ciclo de vida: abierto -> escalado -> resuelto. El sistema solo cubre los dos primeros pasos: 'resuelto' lo pone
el sistema de soporte externo (para la demo, modificando la base a mano).

Reglas:
- El usuario lo pasa siempre el código (el campo user del pedido), nunca un argumento que elija el modelo.
- Un ticket ajeno se comporta igual que uno inexistente.
- create_ticket es idempotente: el mismo usuario con la misma pregunta en el mismo hilo no crea un segundo
  ticket (clave_idempotencia UNIQUE).
- escalate_ticket re-valida el estado al ejecutar (dentro de una transacción con el lock de escritura) y es
  idempotente: un ticket ya escalado no cambia y devuelve el mismo resultado que la primera vez.

Los errores vuelven como resultado ({'error', 'code'}), no como excepción, para que el modelo los pueda leer.
"""
import hashlib
import json
import sqlite3

from backend.db.database import connect, transaction

NOT_FOUND = 'No existe un ticket tuyo con ese número.'


def idempotency_key(user: str, question: str, thread_id: str | None) -> str:
    """Clave de idempotencia: el usuario, la pregunta (sin diferencias de espacios ni mayúsculas) y el hilo."""
    normalized = ' '.join(question.split()).lower()
    return hashlib.sha256(json.dumps([user, normalized, thread_id]).encode()).hexdigest()


def to_dict(row: sqlite3.Row) -> dict:
    """Una fila de tickets como dict, con contexto_recuperado como lista."""
    ticket = dict(row)
    ticket['contexto_recuperado'] = json.loads(ticket['contexto_recuperado'])
    return ticket


def create_ticket(db: str, user: str, question: str, retrieved_context: list[dict],
                  thread_id: str | None = None, trace_id: str | None = None) -> dict:
    """Abre un ticket en estado 'abierto', o devuelve el que ya existía para el mismo pedido.

    Args:
        db: ruta de tickets.db.
        user: dueño del ticket.
        question: la pregunta que no se pudo responder.
        retrieved_context: lo que trajo el RAG antes de fallar, aunque no haya alcanzado.
        thread_id: el hilo de conversación desde el que se abrió, si hay.
        trace_id: el pedido que lo creó.

    Returns:
        {'ticket': el ticket, 'created': False si ya existía}.
    """
    key = idempotency_key(user, question, thread_id)
    with transaction(db, immediate=True) as con:
        cur = con.execute(
            'INSERT INTO tickets (usuario, pregunta, contexto_recuperado, clave_idempotencia, thread_id, trace_id) '
            'VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (clave_idempotencia) DO NOTHING',
            (user, question, json.dumps(retrieved_context, ensure_ascii=False), key, thread_id, trace_id))
        row = con.execute('SELECT * FROM tickets WHERE clave_idempotencia = ?', (key,)).fetchone()
    return {'ticket': to_dict(row), 'created': cur.rowcount == 1}


def get_ticket(db: str, user: str, ticket_id: int) -> dict | None:
    """El ticket, solo si es de user; None si no existe o es ajeno."""
    con = connect(db)
    try:
        row = con.execute('SELECT * FROM tickets WHERE id = ? AND usuario = ?', (ticket_id, user)).fetchone()
    finally:
        con.close()
    return to_dict(row) if row else None


def list_tickets(db: str, user: str) -> list[dict]:
    """Los tickets de user, del más nuevo al más viejo."""
    con = connect(db)
    try:
        rows = con.execute('SELECT * FROM tickets WHERE usuario = ? ORDER BY id DESC', (user,)).fetchall()
    finally:
        con.close()
    return [to_dict(r) for r in rows]


def escalate_ticket(db: str, user: str, ticket_id: int, reason: str) -> dict:
    """Deriva un ticket propio en estado 'abierto' al sistema de soporte externo.

    Args:
        db: ruta de tickets.db.
        user: quien pide el escalamiento; solo puede escalar sus tickets.
        ticket_id: el ticket.
        reason: motivo del escalamiento.

    Returns:
        {'ticket': el ticket escalado} si se escaló o ya estaba escalado (sin modificarlo), o
        {'error', 'code'} con code 'not_found' (inexistente o ajeno) o 'resolved' (ya resuelto).
    """
    with transaction(db, immediate=True) as con:     # el estado se lee y se cambia sin que otro pedido intervenga
        row = con.execute('SELECT * FROM tickets WHERE id = ? AND usuario = ?', (ticket_id, user)).fetchone()
        if row is None:
            return {'error': NOT_FOUND, 'code': 'not_found'}
        if row['estado'] == 'resuelto':
            return {'error': f'El ticket {ticket_id} ya está resuelto: no se puede escalar.', 'code': 'resolved'}
        if row['estado'] == 'abierto':
            con.execute("UPDATE tickets SET estado = 'escalado', motivo_escalamiento = ? "
                        "WHERE id = ? AND usuario = ? AND estado = 'abierto'", (reason, ticket_id, user))
            row = con.execute('SELECT * FROM tickets WHERE id = ?', (ticket_id,)).fetchone()
    return {'ticket': to_dict(row)}
