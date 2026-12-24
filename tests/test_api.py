import os
from datetime import datetime, timedelta, timezone

import jwt
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from app.main import create_app
from app.search import MODEL, MODEL_DIR, PaperSearch


class ExampleSearch:
    passages = [
        {"passage_id": "paper:0", "arxiv_id": "paper", "title": "Test paper",
         "text": "A fragment about compilers.", "url": "https://arxiv.org/abs/paper", "score": 1.5},
    ]

    def search(self, question, top_k):
        return self.passages[:top_k]


@pytest.fixture
def client_factory(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("API_USER", "reader")
    monkeypatch.setenv("API_PASSWORD", "test-password-only")
    monkeypatch.setenv("JWT_SECRET", "for-tests-only-".ljust(40, "x"))
    command.upgrade(Config("alembic.ini"), "head")
    return lambda load_search=ExampleSearch: TestClient(create_app(load_search=load_search))


@pytest.fixture
def client(client_factory):
    with client_factory() as client:
        yield client


def login(client, username="reader"):
    res = client.post("/auth/token", json={"username": username, "password": "test-password-only"})
    assert res.status_code == 200
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def submit(client, headers, question="How does the compiler work?"):
    res = client.post("/forward", headers=headers, json={"question": question, "top_k": 1})
    assert res.status_code == 200
    return res.json()


def test_info(client):
    response = client.get("/info")
    assert response.status_code == 200
    assert response.json() == {
        "name": "Research Assistant", "description": "Поиск фрагментов аннотаций arXiv по вопросу",
        "model": MODEL, "passages": 1,
    }
    assert client.get("/docs").status_code == 200


def test_forward_and_history(client):
    headers = login(client)
    row = submit(client, headers)
    assert row == {"id": 1, "question": "How does the compiler work?", "model": MODEL,
                   "hits": ExampleSearch.passages}
    assert client.get("/history/1", headers=headers).json() == row


@pytest.mark.skipif(not (MODEL_DIR / "model.onnx").is_file(), reason="MiniLM weights not downloaded")
def test_forward_with_minilm(client_factory, monkeypatch):
    papers = [
        {"arxiv_id": "a", "versioned_id": "av1", "title": "Astronomy",
         "abstract": "Astronomers use telescopes to observe distant galaxies."},
        {"arxiv_id": "b", "versioned_id": "bv1", "title": "Translation",
         "abstract": "Machine translation uses neural networks to translate text between languages."},
    ]
    monkeypatch.setattr("app.search.load_snapshot", lambda: papers)
    with client_factory(PaperSearch.load) as client:
        row = submit(client, login(client), "How do astronomers observe distant galaxies?")
        assert [hit["passage_id"] for hit in row["hits"]] == ["av1:0"]


@pytest.mark.parametrize("body", [{}, {"question": "   "}, {"question": "Test?", "top_k": 0},
                                  {"question": "Test?", "top_k": 11}])
def test_invalid_search(client, body):
    headers = login(client)
    assert client.post("/forward", json=body, headers=headers).status_code == 422
    assert client.get("/history", headers=headers).json() == []


def test_login_and_protected_routes(client):
    assert client.post("/auth/token", json={"username": "reader", "password": "wrong"}).status_code == 401
    token = login(client)["Authorization"].split()[1]
    claims = jwt.decode(token, os.environ["JWT_SECRET"], algorithms=["HS256"])
    assert claims["sub"] == "reader"
    assert claims["exp"] > datetime.now(timezone.utc).timestamp()
    assert client.post("/forward", json={"question": "Test?"}).status_code == 401


def test_filter_then_paginate(client):
    headers = login(client)
    for question in ["GPU one", "NLP", "gpu two", "GPU three", "NLP four"]:
        submit(client, headers, question)

    def page(q, offset):
        res = client.get("/history", headers=headers, params={"q": q, "offset": offset, "limit": 2})
        assert res.status_code == 200
        return [entry["id"] for entry in res.json()]

    assert page("gpu", 0) == [1, 3]
    assert page("gpu", 2) == [4]
    assert page("absent", 0) == []
    for params in [{"limit": 0}, {"limit": -1}, {"offset": -1}]:
        assert client.get("/history", headers=headers, params=params).status_code == 422


def test_delete_and_restart(client_factory):
    with client_factory() as client:
        headers = login(client)
        url = f"/history/{submit(client, headers)['id']}"
        now = datetime.now(timezone.utc)
        expired = jwt.encode({"sub": "reader", "exp": now - timedelta(minutes=1)},
                             os.environ["JWT_SECRET"], algorithm="HS256")
        wrong_key = jwt.encode({"sub": "reader", "exp": now + timedelta(hours=1)},
                               "another-test-key-".ljust(40, "x"), algorithm="HS256")
        assert client.delete(url).status_code == 401
        for token in ("invalid", expired, wrong_key):
            assert client.delete(url, headers={"Authorization": f"Bearer {token}"}).status_code == 401
            assert client.get(url, headers=headers).status_code == 200

    with client_factory() as client:
        assert client.get(url, headers=headers).status_code == 200
        assert client.delete(url, headers=headers).status_code == 204

    with client_factory() as client:
        assert client.get(url, headers=headers).status_code == 404
        assert client.delete(url, headers=headers).status_code == 404
        assert client.get("/history", headers=headers).json() == []


def test_other_user_cannot_read_or_delete(client_factory, monkeypatch):
    with client_factory() as client:
        url = f"/history/{submit(client, login(client))['id']}"
    monkeypatch.setenv("API_USER", "another-reader")
    with client_factory() as client:
        headers = login(client, "another-reader")
        assert client.get("/history", headers=headers).json() == []
        assert client.get(url, headers=headers).status_code == 403
        assert client.delete(url, headers=headers).status_code == 403
