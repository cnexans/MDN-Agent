import chromadb
import pytest
from chromadb.config import Settings as ChromaSettings
from dotenv import dotenv_values
from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.config import ConfigError, load_settings
from backend.rag import versions
from backend.rag.ingestion.ingestor import default_collection_name
from backend.rag.v0_naive import NaiveRAG
from tests.conftest import ENV_EXAMPLE
from tests.test_api import FakeLLM, FakeRetriever

COLLECTION = default_collection_name('text-embedding-3-small', 'v0_headings')


# --- configuración ---------------------------------------------------------

def test_env_example_defines_everything_but_credentials():
    values = dotenv_values(ENV_EXAMPLE)
    empty = {name for name, value in values.items() if not value}
    assert empty == {'OPENAI_API_KEY', 'EVAL_API_KEY'}                         # solo la del proveedor (y la opcional) quedan vacías
    settings = load_settings()                                                 # la de los tests es la de .env.example
    assert (settings.top_k, settings.min_score, settings.max_tool_steps, settings.rewrite_prompt) == (20, 0.3, 4, 'rewrite')
    assert settings.embedding_model_name == 'text-embedding-3-small' and settings.embedding_dimension == 1536
    assert settings.llm_max_output_tokens is None                              # 'none': sin tope
    assert settings.sanitize_allowed_domains == ('developer.mozilla.org',)
    assert settings.judge_models == ('openai:gpt-6.1-terra', 'openai:gpt-6.1-sol')


def test_missing_and_invalid_variables_are_reported_together(monkeypatch):
    monkeypatch.delenv('TOP_K')
    monkeypatch.setenv('MIN_SCORE', 'alto')
    monkeypatch.setenv('GENERATION_MODEL', 'gpt-6-luna')                        # sin proveedor
    monkeypatch.setenv('REWRITE_PROMPT', 'otro')
    with pytest.raises(ConfigError) as e:
        load_settings(require=['OPENAI_API_KEY'])
    message = str(e.value)
    for name in ['TOP_K: falta', 'MIN_SCORE', 'GENERATION_MODEL', 'REWRITE_PROMPT', 'OPENAI_API_KEY: falta']:
        assert name in message


def test_malformed_api_keys_fail_without_showing_the_value(monkeypatch):
    monkeypatch.setenv('API_KEYS', 'secreto-sin-cliente')
    with pytest.raises(ConfigError, match='API_KEYS') as e:
        load_settings()
    assert 'secreto-sin-cliente' not in str(e.value)


def test_tools_model_must_be_openai(monkeypatch):
    monkeypatch.setenv('TOOLS_MODEL', 'bedrock:global.anthropic.claude-sonnet-4-6')
    with pytest.raises(ConfigError, match='TOOLS_MODEL'):
        load_settings()


def test_api_fails_fast_without_credentials():
    with pytest.raises(ConfigError) as e:
        with TestClient(create_app()):                                         # las versiones reales: piden las claves
            pass
    assert 'OPENAI_API_KEY: falta' in str(e.value) and 'API_KEYS: falta' in str(e.value)


def test_api_fails_fast_with_invalid_config(monkeypatch):
    monkeypatch.setenv('EMBEDDING_DIMENSION', '0')
    with pytest.raises(ConfigError, match='EMBEDDING_DIMENSION'):
        with fake_client():
            pass


# --- la versión actual sale de la configuración -----------------------------

def test_current_version_from_settings_matches_its_hardcoded_twin():
    """v3d con la configuración de .env.example arma lo mismo que v3c (fija en el código) más el saneamiento."""
    v3d = versions.build_v3d_sanitize_luna('data/chroma').describe()
    v3c = versions.build_v3c_sanitize_output_luna('data/chroma').describe()
    assert v3d.pop('sanitize_input') and not v3c.pop('sanitize_input')
    assert {**v3d, 'system': None} == {**v3c, 'system': None}
    assert v3d['k'] == 20 and v3d['min_score'] == 0.3 and v3d['collection'] == COLLECTION
    assert v3d['generation_model'] == v3d['router_model'] == v3d['tools_model'] == 'gpt-6-luna'


def test_current_version_follows_the_environment(monkeypatch):
    monkeypatch.setenv('TOP_K', '7')
    monkeypatch.setenv('MAX_TOOL_STEPS', '2')
    monkeypatch.setenv('LLM_MAX_OUTPUT_TOKENS', '500')
    agent = versions.build_v3d_sanitize_luna('data/chroma')
    assert (agent.k, agent.max_tool_steps, agent.rag.llm.max_tokens) == (7, 2, 500)
    assert versions.build_v3c_sanitize_output_luna('data/chroma').k == 20     # las anteriores no cambian


# --- /ready ----------------------------------------------------------------

def fake_client():
    return TestClient(create_app(rag_factories={'v0_naive': lambda: NaiveRAG(FakeRetriever(), FakeLLM(), k=2)},
                                 default_version='v0_naive', api_keys={'secreta': 'frontend'}))


def make_index(path, name=COLLECTION, model='text-embedding-3-small', dimension=1536, n=2):
    client = chromadb.PersistentClient(path=str(path), settings=ChromaSettings(anonymized_telemetry=False))
    collection = client.create_collection(name, metadata={'hnsw:space': 'cosine', 'embedding_model': model})
    if n:
        collection.add(ids=[f'c{i}' for i in range(n)], documents=['texto'] * n,
                       embeddings=[[1.0] + [0.0] * (dimension - 1)] * n)


def ready(tmp_path, monkeypatch):
    monkeypatch.setenv('CHROMA_DIR', str(tmp_path / 'chroma'))
    with fake_client() as client:
        assert client.get('/health').json() == {'status': 'ok'}               # liveness: siempre
        return client.get('/ready')


def test_ready_when_index_matches_embedding_model(tmp_path, monkeypatch):
    make_index(tmp_path / 'chroma')
    r = ready(tmp_path, monkeypatch)
    assert r.status_code == 200 and r.json() == {'status': 'ready'}


@pytest.mark.parametrize('index, reason', [
    (dict(model='text-embedding-3-large'), 'text-embedding-3-large'),         # otro modelo en la metadata
    (dict(dimension=8), 'dimensión 8'),                                         # otra dimensión
    (dict(name='mdn_v0_headings_otro-modelo'), COLLECTION),                     # falta la colección
    (dict(n=0), 'vacía'),
])
def test_not_ready_when_index_does_not_match(tmp_path, monkeypatch, index, reason):
    make_index(tmp_path / 'chroma', **index)
    r = ready(tmp_path, monkeypatch)
    assert r.status_code == 503 and r.json()['status'] == 'not_ready' and reason in r.json()['reason']


def test_not_ready_without_index(tmp_path, monkeypatch):
    r = ready(tmp_path, monkeypatch)                                            # CHROMA_DIR no existe
    assert r.status_code == 503 and 'No existe el índice' in r.json()['reason']


def test_not_ready_when_configured_dimension_differs(tmp_path, monkeypatch):
    make_index(tmp_path / 'chroma')
    monkeypatch.setenv('EMBEDDING_DIMENSION', '3072')
    assert ready(tmp_path, monkeypatch).status_code == 503
