import threading
import time

import pytest
import uvicorn
from fastapi.testclient import TestClient
from gradio_client import Client

from anthology_rag.agent import Filters, build_graph
from anthology_rag.db import build_or_update
from anthology_rag.web import create_app
from tests.fakes import PAPERS, FakeAnthology, FakeEmbeddings
from tests.test_agent import FakeLLM


@pytest.fixture
def store(tmp_path):
    return build_or_update(FakeAnthology(PAPERS), "v1", tmp_path, FakeEmbeddings())


def client_for(store, filters):
    return TestClient(create_app(build_graph(FakeLLM(filters), store)))


def test_chat_returns_papers_from_the_graph(store):
    client = client_for(store, [Filters(topic="speech recognition")])
    body = client.post("/chat", json={"message": "speech papers"}).json()
    assert "Speech recognition with transformers" in body["reply"]
    assert body["reply"].startswith("1. Speech recognition with transformers")


def test_chat_thread_id_continues_the_conversation(store):
    client = client_for(
        store, [Filters(topic="translation", num_results=1), Filters(topic="x", more=True)]
    )
    first = client.post("/chat", json={"message": "translation, 1 paper"}).json()
    second = client.post("/chat", json={"message": "more", "thread_id": first["thread_id"]}).json()
    assert second["thread_id"] == first["thread_id"]
    # "more" continues after the paper already shown, so numbering goes on at 2.
    assert second["reply"].startswith("2. ")
    assert second["reply"] != first["reply"]


def test_chat_without_thread_id_starts_a_new_conversation(store):
    client = client_for(
        store, [Filters(topic="translation", num_results=1), Filters(topic="translation")]
    )
    first = client.post("/chat", json={"message": "translation"}).json()
    second = client.post("/chat", json={"message": "translation"}).json()
    assert second["thread_id"] != first["thread_id"]


def test_chat_reply_to_small_talk_skips_search(store):
    client = client_for(store, [Filters(reply="Hello!")])
    assert client.post("/chat", json={"message": "hi"}).json()["reply"] == "Hello!"


def test_browser_ui_is_served(store):
    client = client_for(store, [])
    response = client.get("/")
    assert response.status_code == 200
    assert "gradio" in response.text.lower()


def test_chat_returns_applied_filters_only_for_searches(store):
    client = client_for(
        store, [Filters(topic="translation", year_from=2022, venues=["acl"]), Filters(reply="Hi")]
    )
    search = client.post("/chat", json={"message": "translation acl 2022"}).json()
    assert search["filters"] == {"topic": "translation", "year_from": 2022, "venues": ["acl"]}
    assert client.post("/chat", json={"message": "hi"}).json()["filters"] is None


def test_browser_ui_shows_search_line_like_the_cli(store):
    app = create_app(
        build_graph(
            FakeLLM([Filters(topic="translation", year_from=2022), Filters(reply="Hi")]), store
        )
    )
    server = uvicorn.Server(
        uvicorn.Config(app, port=8766, log_level="error", timeout_graceful_shutdown=1)
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    try:
        ui = Client("http://127.0.0.1:8766/", verbose=False)
        search = ui.predict("translation since 2022", api_name="/respond")
        assert search.startswith("[search] {'topic': 'translation', 'year_from': 2022}\n\n1. ")
        assert ui.predict("hi", api_name="/respond") == "Hi"
    finally:
        server.should_exit = True
        thread.join()
