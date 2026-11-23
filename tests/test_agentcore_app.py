"""Tests for the AgentCore Runtime entrypoint (no AWS: the agent is stubbed)."""
import pytest

pytest.importorskip("strands")
pytest.importorskip("bedrock_agentcore")

from starlette.testclient import TestClient  # noqa: E402

from src.agents import agentcore_app  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    asked = []

    def fake_agent(prompt):
        asked.append(prompt)
        return f"answer to: {prompt}"

    monkeypatch.setattr(agentcore_app, "_agent", lambda: fake_agent)
    with TestClient(agentcore_app.app) as test_client:
        test_client.asked = asked
        yield test_client


def test_health_check_needs_no_agent(client):
    assert client.get("/ping").status_code == 200
    assert client.asked == []


def test_invocation_routes_the_prompt_to_the_agent(client):
    response = client.post("/invocations", json={"prompt": "  n_eff for 1.5um x 400nm?  "})
    assert response.status_code == 200
    assert response.json() == {"result": "answer to: n_eff for 1.5um x 400nm?"}
    assert client.asked == ["n_eff for 1.5um x 400nm?"]


@pytest.mark.parametrize("payload", [{}, {"prompt": ""}, {"prompt": "   "}, {"prompt": 42}, {"input": "hi"}])
def test_invocation_without_a_prompt_is_rejected(client, payload):
    response = client.post("/invocations", json=payload)
    assert "error" in response.json()
    assert client.asked == []
