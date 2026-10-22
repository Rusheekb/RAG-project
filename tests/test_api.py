import json

import pytest
from fastapi.testclient import TestClient

from rag.api import create_app


@pytest.fixture
def client(pipeline):
    with TestClient(create_app(pipeline)) as client:
        yield client


def test_health(client, chunks):
    assert client.get("/health").json() == {"status": "ok", "chunks": len(chunks)}


def test_query_returns_answer_with_citations(client):
    body = client.post("/query", json={"question": "walrus operator"}).json()
    assert body["citations"][0]["doc_id"] == "walrus"
    assert len(body["contexts"]) == 3


def test_query_validates_input(client):
    assert client.post("/query", json={"question": ""}).status_code == 422
    assert client.post("/query", json={"question": "x", "mode": "bogus"}).status_code == 422


def test_stream_emits_server_sent_events(client):
    response = client.post("/query/stream", json={"question": "walrus operator", "top_k": 2})
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [
        json.loads(line[len("data: ") :])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    assert events[0]["type"] == "sources" and len(events[0]["contexts"]) == 2
    assert events[-1]["type"] == "done"


def test_index_page_is_served(client):
    assert "<html" in client.get("/").text
