import pytest


@pytest.fixture(autouse=True)
def isolated_api_env(tmp_path, monkeypatch):
    """La API de los tests no lee el .env del repo y usa una tickets.db temporal, no la de data/."""
    import backend.api.main
    monkeypatch.setattr(backend.api.main, 'load_dotenv', lambda *a, **kw: None)
    monkeypatch.setenv('TICKETS_DB', str(tmp_path / 'tickets.db'))
