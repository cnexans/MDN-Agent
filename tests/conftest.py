from pathlib import Path

import pytest
from dotenv import dotenv_values

from backend.config import CREDENTIALS

ENV_EXAMPLE = Path(__file__).resolve().parents[1] / '.env.example'


@pytest.fixture(autouse=True)
def isolated_api_env(tmp_path, monkeypatch):
    """Los tests usan la configuración de .env.example, sin credenciales, sin leer el .env del repo, con una
    tickets.db temporal y un índice de Chroma que no existe (no el de data/)."""
    import backend.api.main
    monkeypatch.setattr(backend.api.main, 'load_dotenv', lambda *a, **kw: None)
    for name, value in dotenv_values(ENV_EXAMPLE).items():
        if value:
            monkeypatch.setenv(name, value)
    for name in CREDENTIALS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('TICKETS_DB', str(tmp_path / 'tickets.db'))
    monkeypatch.setenv('CHROMA_DIR', str(tmp_path / 'chroma'))
