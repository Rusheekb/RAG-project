"""Exercise ClaudeLLM against a mocked HTTP transport: checks the request we send
and that we parse a streamed response, without a network call or API key."""

import json

import anthropic
import httpx2
import pytest

from rag.generation.llm import ClaudeLLM, RefusalError


def _sse(events: list[tuple[str, dict]]) -> bytes:
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events).encode()


def _stream_body(text_parts: list[str], stop_reason: str = "end_turn") -> bytes:
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 42, "output_tokens": 0},
    }
    events = [
        ("message_start", {"type": "message_start", "message": message}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
    ]
    events += [
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": part},
            },
        )
        for part in text_parts
    ]
    events += [
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": 7},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return _sse(events)


def _client(body: bytes, captured: list) -> anthropic.Anthropic:
    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(request)
        return httpx2.Response(200, content=body, headers={"content-type": "text/event-stream"})

    return anthropic.Anthropic(
        api_key="test-key",
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )


def test_streams_text_and_reports_usage():
    captured: list = []
    llm = ClaudeLLM(
        "claude-opus-5-5", client=_client(_stream_body(["Use 4 ", "spaces [1]."]), captured)
    )
    stream = llm.stream("system prompt", "question")
    assert "".join(stream.text_chunks) == "Use 4 spaces [1]."
    assert stream.usage == {"input_tokens": 42, "output_tokens": 7}

    sent = json.loads(captured[0].content)
    assert sent["model"] == "claude-opus-5-5"
    assert sent["system"] == "system prompt"
    assert sent["fallbacks"] == "default"
    assert sent["thinking"] == {"type": "adaptive"}
    assert "server-side-fallback-2026-07-01" in captured[0].headers["anthropic-beta"]


def test_refusal_raises():
    llm = ClaudeLLM("claude-opus-5-5", client=_client(_stream_body([], "refusal"), []))
    with pytest.raises(RefusalError):
        list(llm.stream("s", "q").text_chunks)
