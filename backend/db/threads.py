"""Hilos de conversación del chat en tickets.db: cada hilo es de un usuario y guarda sus mensajes con el
trace_id y el estado de cada respuesta, para depurar conversaciones largas.

Un hilo ajeno se comporta igual que uno inexistente. La evaluación no guarda hilos.
"""
import json
import uuid

from backend.db.database import connect, transaction

TITLE_CHARS = 80   # el título por defecto es el comienzo de la primera pregunta


def create_thread(db: str, user: str, title: str | None = None) -> dict:
    """Crea un hilo vacío de user y lo devuelve."""
    thread_id = uuid.uuid4().hex
    with transaction(db) as con:
        con.execute('INSERT INTO threads (id, user, title) VALUES (?, ?, ?)', (thread_id, user, title))
        row = con.execute('SELECT * FROM threads WHERE id = ?', (thread_id,)).fetchone()
    return dict(row)


def thread_exists(db: str, user: str, thread_id: str) -> bool:
    """Si el hilo existe y es de user."""
    con = connect(db)
    try:
        return con.execute('SELECT 1 FROM threads WHERE id = ? AND user = ?', (thread_id, user)).fetchone() is not None
    finally:
        con.close()


def list_threads(db: str, user: str) -> list[dict]:
    """Los hilos de user, del último que tuvo actividad al más viejo, con su cantidad de mensajes y de tickets."""
    con = connect(db)
    try:
        rows = con.execute(
            'SELECT t.*, (SELECT COUNT(*) FROM messages m WHERE m.thread_id = t.id) AS n_messages, '
            '(SELECT COUNT(*) FROM tickets k WHERE k.thread_id = t.id) AS n_tickets '
            'FROM threads t WHERE t.user = ? ORDER BY t.updated_at DESC, t.rowid DESC', (user,)).fetchall()
    finally:
        con.close()
    return [dict(r) for r in rows]


def get_thread(db: str, user: str, thread_id: str) -> dict | None:
    """El hilo con sus mensajes (con el estado de cada respuesta) y los tickets abiertos desde él; None si no
    existe o es ajeno."""
    con = connect(db)
    try:
        row = con.execute('SELECT * FROM threads WHERE id = ? AND user = ?', (thread_id, user)).fetchone()
        if row is None:
            return None
        messages = con.execute('SELECT id, role, content, trace_id, state, created_at FROM messages '
                               'WHERE thread_id = ? ORDER BY id', (thread_id,)).fetchall()
        tickets = con.execute('SELECT id, estado, pregunta, fecha_creacion FROM tickets '
                              'WHERE thread_id = ? AND usuario = ? ORDER BY id', (thread_id, user)).fetchall()
    finally:
        con.close()
    return {**dict(row),
            'messages': [{**dict(m), 'state': json.loads(m['state']) if m['state'] else None} for m in messages],
            'tickets': [dict(t) for t in tickets]}


def add_turn(db: str, user: str, thread_id: str, question: str, answer: str, trace_id: str,
             state: dict | None = None) -> bool:
    """Guarda una pregunta y su respuesta en el hilo.

    Args:
        db: ruta de tickets.db.
        user: dueño del hilo.
        thread_id: el hilo.
        question: el mensaje del usuario.
        answer: la respuesta.
        trace_id: el pedido que la generó (los dos mensajes lo llevan).
        state: el estado de la respuesta (chunks recuperados, citas, tokens...).

    Returns:
        False si el hilo no existe o es ajeno (no guarda nada).
    """
    with transaction(db) as con:
        row = con.execute('SELECT title FROM threads WHERE id = ? AND user = ?', (thread_id, user)).fetchone()
        if row is None:
            return False
        con.executemany(
            'INSERT INTO messages (thread_id, role, content, trace_id, state) VALUES (?, ?, ?, ?, ?)',
            [(thread_id, 'user', question, trace_id, None),
             (thread_id, 'assistant', answer, trace_id,
              json.dumps(state, ensure_ascii=False) if state is not None else None)])
        con.execute("UPDATE threads SET updated_at = datetime('now'), title = COALESCE(title, ?) WHERE id = ?",
                    (' '.join(question.split())[:TITLE_CHARS], thread_id))
    return True
