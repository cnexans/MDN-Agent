"""Base SQLite del asistente (tickets.db): tickets de soporte e hilos de conversación del chat."""
from backend.db.database import connect, init_db, transaction

__all__ = ['connect', 'init_db', 'transaction']
