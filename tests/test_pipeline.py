from rag.generation.llm import FakeLLM
from rag.generation.prompts import NO_ANSWER, SYSTEM_PROMPT
from rag.pipeline import RAGPipeline


def test_stream_event_order(pipeline):
    events = list(pipeline.stream("walrus operator"))
    types = [e["type"] for e in events]
    assert types[0] == "sources"
    assert types[-1] == "done"
    assert set(types[1:-1]) == {"token"}


def test_answer_has_citations_and_timings(pipeline):
    answer = pipeline.ask("walrus operator")
    assert answer.answer.endswith("[1].")
    assert answer.citations[0].doc_id == answer.contexts[0].chunk.doc_id
    assert {"retrieval", "generation", "total", "time_to_first_token"} <= set(answer.timings_ms)


def test_prompt_contains_numbered_sources(pipeline, fake_llm):
    pipeline.ask("walrus operator")
    system, user = fake_llm.calls[0]
    assert system == SYSTEM_PROMPT
    assert '<source id="1"' in user and user.endswith("Question: walrus operator")


def test_overrides_are_applied(pipeline):
    answer = pipeline.ask("walrus operator", top_k=1, mode="sparse")
    assert len(answer.contexts) == 1
    assert answer.contexts[0].retriever == "sparse"


def test_abstention_reply_is_passed_through(retriever):
    pipeline = RAGPipeline(retriever, FakeLLM(reply=NO_ANSWER), top_k=2, rerank=False)
    answer = pipeline.ask("capital of Australia?")
    assert answer.answer == NO_ANSWER
    assert answer.citations == []
