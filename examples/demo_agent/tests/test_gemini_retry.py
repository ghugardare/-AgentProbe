"""Tests for Gemini retry behavior."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from examples.demo_agent import agent


class FakeAPIError(Exception):
    def __init__(self, code: int):
        super().__init__(f"HTTP {code}")
        self.code = code


def _fake_response():
    return SimpleNamespace(
        text="ok",
        usage_metadata=SimpleNamespace(
            prompt_token_count=10,
            candidates_token_count=5,
            total_token_count=15,
        ),
    )


def _install_fake_google(monkeypatch, generate_content):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(agent.time, "sleep", lambda _: None)

    fake_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=generate_content)
    )

    fake_errors = SimpleNamespace(APIError=FakeAPIError)
    fake_genai = SimpleNamespace(Client=lambda api_key: fake_client)

    original_import = __import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "google":
            return SimpleNamespace(genai=fake_genai)
        if name == "google.genai":
            return fake_genai
        if name == "google.genai.errors":
            return fake_errors
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", fake_import)


def test_retry_on_503_then_success(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def generate_content(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise FakeAPIError(503)
        return _fake_response()

    _install_fake_google(monkeypatch, generate_content)

    response = agent._call_gemini("hello", "gemini-test")

    assert response.text == "ok"
    assert calls["n"] == 2


def test_retry_on_429_then_success(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def generate_content(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise FakeAPIError(429)
        return _fake_response()

    _install_fake_google(monkeypatch, generate_content)

    response = agent._call_gemini("hello", "gemini-test")

    assert response.text == "ok"
    assert calls["n"] == 2


def test_no_retry_on_400(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def generate_content(**kwargs):
        calls["n"] += 1
        raise FakeAPIError(400)

    _install_fake_google(monkeypatch, generate_content)

    with pytest.raises(FakeAPIError):
        agent._call_gemini("hello", "gemini-test")

    assert calls["n"] == 1


def test_raise_after_three_retryable_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"n": 0}

    def generate_content(**kwargs):
        calls["n"] += 1
        raise FakeAPIError(503)

    _install_fake_google(monkeypatch, generate_content)

    with pytest.raises(FakeAPIError):
        agent._call_gemini("hello", "gemini-test")

    assert calls["n"] == 3


def test_success_without_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def generate_content(**kwargs):
        calls["n"] += 1
        return _fake_response()

    _install_fake_google(monkeypatch, generate_content)

    response = agent._call_gemini("hello", "gemini-test")

    assert response.text == "ok"
    assert calls["n"] == 1