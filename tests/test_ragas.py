import asyncio
from types import SimpleNamespace

import pytest

from evaluacion.ragas_metrics import RAGAS_COLUMNS, RagasScorer


class FakeMetric:
    def __init__(self, value):
        self.value, self.calls = value, []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.value, Exception):
            raise self.value
        return SimpleNamespace(value=self.value)


def metrics(**values):
    return {name: FakeMetric(values.get(name, 0.5)) for name in RAGAS_COLUMNS}


def test_score_one_in_domain_uses_reference_and_contexts():
    m = metrics(ragas_faithfulness=1, ragas_context_recall=RuntimeError('timeout'))
    q = {'id': 'q', 'pregunta': '¿closure?', 'respuesta_esperada': 'ref', 'chunk_ids': ['c#1']}
    scores = asyncio.run(RagasScorer('openai:x', 'e')._score_one(m, q, 'resp', ['ctx']))
    assert scores == {'ragas_faithfulness': 1.0, 'ragas_answer_relevancy': 0.5,
                      'ragas_context_precision': 0.5, 'ragas_context_recall': None}    # la que falla queda en None
    assert m['ragas_context_precision'].calls[0] == {'user_input': '¿closure?', 'reference': 'ref',
                                                     'retrieved_contexts': ['ctx']}


def test_score_one_out_of_domain_only_faithfulness():
    m = metrics()
    q = {'id': 'fd', 'pregunta': 'hola', 'respuesta_esperada': 'saluda'}
    scores = asyncio.run(RagasScorer('openai:x', 'e')._score_one(m, q, 'resp', []))
    assert scores == {'ragas_faithfulness': 0.5}
    assert not m['ragas_answer_relevancy'].calls


def test_only_openai_is_supported():
    with pytest.raises(ValueError, match='openai'):
        RagasScorer('bedrock:claude', 'e')
