import pytest
from pydantic import BaseModel

from backend.llm.chat import BedrockChat, OpenAIChat, create_chat


class Verdict(BaseModel):
    reason: str
    verdict: str


class FakeBedrock:
    """Cliente bedrock-runtime falso: guarda los pedidos y devuelve una respuesta de Converse."""

    def __init__(self, content):
        self.content, self.calls = content, []

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        return {'output': {'message': {'content': self.content}}, 'usage': {'totalTokens': 42}, 'stopReason': 'x'}


def test_create_chat_picks_provider_and_keeps_spec():
    chat = create_chat('openai:gpt-4.1', temperature=0)
    assert isinstance(chat, OpenAIChat) and chat.name == 'gpt-4.1' and chat.spec == 'openai:gpt-4.1'
    assert chat.temperature == 0
    chat = create_chat('bedrock:global.anthropic.claude-sonnet-4-6')
    assert isinstance(chat, BedrockChat) and chat.name == 'global.anthropic.claude-sonnet-4-6'


@pytest.mark.parametrize('spec', ['gpt-4.1', 'openai:', 'otro:modelo'])
def test_create_chat_rejects_bad_specs(spec):
    with pytest.raises(ValueError, match='proveedor:modelo'):
        create_chat(spec)


def test_bedrock_generate_forces_tool_with_schema():
    chat = BedrockChat('m', temperature=0)
    chat._client = FakeBedrock([{'toolUse': {'name': 'answer', 'input': {'reason': 'r', 'verdict': 'correct'}}}])
    out = chat.generate('sys', 'q', Verdict)
    assert out == Verdict(reason='r', verdict='correct') and chat.tokens_used == 42
    call = chat._client.calls[0]
    assert call['toolConfig']['toolChoice'] == {'tool': {'name': 'answer'}}
    assert call['toolConfig']['tools'][0]['toolSpec']['inputSchema']['json'] == Verdict.model_json_schema()
    assert call['system'] == [{'text': 'sys'}] and call['inferenceConfig']['temperature'] == 0


def test_bedrock_generate_without_tool_use_raises():
    chat = BedrockChat('m')
    chat._client = FakeBedrock([{'text': 'no quiero'}])
    with pytest.raises(ValueError, match='estructurada'):
        chat.generate('sys', 'q', Verdict)


def test_bedrock_complete_passes_history():
    chat = BedrockChat('m')
    chat._client = FakeBedrock([{'text': 'Hola '}, {'text': 'mundo'}])
    assert chat.complete('sys', 'q', [{'role': 'user', 'content': 'a'}, {'role': 'assistant', 'content': 'b'}]) == 'Hola mundo'
    assert [m['role'] for m in chat._client.calls[0]['messages']] == ['user', 'assistant', 'user']


def test_openai_chat_retries_without_temperature_when_model_rejects_it():
    import httpx
    from openai import BadRequestError
    from types import SimpleNamespace
    from backend.llm.chat import OpenAIChat

    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if 'temperature' in kwargs:
            raise BadRequestError("Unsupported value: 'temperature' does not support 0 with this model.",
                                  response=httpx.Response(400, request=httpx.Request('POST', 'http://x')), body=None)
        return SimpleNamespace(usage=SimpleNamespace(total_tokens=7, prompt_tokens=5, completion_tokens=2),
                               choices=[SimpleNamespace(message=SimpleNamespace(content='ok'))])

    chat = OpenAIChat('gpt-6-luna', api_key='test', temperature=0)
    chat._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert chat.complete('s', 'u') == 'ok' and chat.complete('s', 'u') == 'ok'
    assert ['temperature' in c for c in calls] == [True, False, False]     # después del rechazo ya no la manda
    assert chat.tokens_used == 14
    assert chat.usage == {'input': 10, 'cached': 0, 'output': 4, 'reasoning': 0}
