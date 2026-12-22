"""Tests for the bearer-token auth on the MCP server (a tiny HTTP server, no physics)."""
import asyncio
import socket
import threading
import time

import pytest

pytest.importorskip("fastmcp")

from fastmcp import Client, FastMCP  # noqa: E402

from mcp_server.auth import build_auth  # noqa: E402

TOKEN = "test-token-123"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server_url():
    app = FastMCP(name="auth-test", auth=build_auth(TOKEN))

    @app.tool()
    def ping() -> dict:
        return {"ok": True}

    port = _free_port()

    def serve():
        asyncio.run(app.run_http_async(
            host="127.0.0.1", port=port, show_banner=False, log_level="warning",
        ))

    threading.Thread(target=serve, daemon=True).start()
    deadline = time.time() + 15
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.1)
    else:
        pytest.fail("auth test server did not start")
    return f"http://127.0.0.1:{port}/mcp"


def test_build_auth_without_token_leaves_server_open():
    assert build_auth(None) is None
    assert build_auth("") is None


def test_request_with_token_succeeds(server_url):
    async def run():
        async with Client(server_url, auth=TOKEN) as client:
            return await client.call_tool("ping", {})
    result = asyncio.run(run())
    assert result.data == {"ok": True}


def test_request_without_or_with_wrong_token_is_rejected(server_url):
    async def run(auth):
        async with Client(server_url, auth=auth) as client:
            return await client.call_tool("ping", {})
    with pytest.raises(Exception):
        asyncio.run(run(None))
    with pytest.raises(Exception):
        asyncio.run(run("wrong-token"))
