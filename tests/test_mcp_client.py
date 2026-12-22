"""Tests for the shared MCP client helper (no server required)."""
import asyncio

import pytest

pytest.importorskip("fastmcp")

from src.tools import mcp_client  # noqa: E402


class _Block:
    def __init__(self, text):
        self.text = text


def test_unwrap_prefers_structured_data():
    class Result:
        data = {"n_eff": 1.8}
        structured_content = {"n_eff": 1.8}
        content = [_Block('{"n_eff": 1.8}')]
    assert mcp_client._unwrap_result(Result()) == {"n_eff": 1.8}


def test_unwrap_falls_back_to_text_content():
    class Result:
        data = None
        structured_content = None
        content = [_Block('{"x": 1}')]
    assert mcp_client._unwrap_result(Result()) == {"x": 1}

    class Plain:
        data = None
        structured_content = None
        content = [_Block("not json")]
    assert mcp_client._unwrap_result(Plain()) == {"result": "not json"}


def test_call_mcp_tool_works_inside_and_outside_an_event_loop(monkeypatch):
    async def fake_call(tool, params):
        return {"tool": tool, "params": params}
    monkeypatch.setattr(mcp_client, "_call", fake_call)

    direct = mcp_client.call_mcp_tool("solve_waveguide_mode", {"width_um": 1.5})
    assert direct == {"tool": "solve_waveguide_mode", "params": {"width_um": 1.5}}

    async def inside_loop():
        return mcp_client.call_mcp_tool("generate_mask", {})
    assert asyncio.run(inside_loop()) == {"tool": "generate_mask", "params": {}}


def test_client_sends_bearer_token_when_configured(monkeypatch):
    from fastmcp.client.auth import BearerAuth
    monkeypatch.setattr(mcp_client, "MCP_SERVER_TOKEN", "secret-token")
    client = mcp_client._make_client()
    auth = client.transport.auth if hasattr(client.transport, "auth") else None
    assert isinstance(auth, BearerAuth)

    monkeypatch.setattr(mcp_client, "MCP_SERVER_TOKEN", None)
    client = mcp_client._make_client()
    assert getattr(client.transport, "auth", None) is None
