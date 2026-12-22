"""Shared helper for calling the MCP physics server from Strands tools."""
import asyncio
import concurrent.futures
import json

from fastmcp import Client
from fastmcp.client.auth import BearerAuth

from src.config.agent_config import MCP_CLIENT_TIMEOUT_S, MCP_SERVER_TOKEN, MCP_SERVER_URL


def _make_client() -> Client:
    auth = BearerAuth(MCP_SERVER_TOKEN) if MCP_SERVER_TOKEN else None
    return Client(MCP_SERVER_URL, auth=auth, timeout=MCP_CLIENT_TIMEOUT_S)


def _unwrap_result(result) -> dict:
    """Convert a fastmcp CallToolResult into a plain JSON-serializable dict."""
    data = getattr(result, "data", None)
    if isinstance(data, dict):
        return data
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    content = getattr(result, "content", None)
    if isinstance(content, list):
        for block in content:
            text = getattr(block, "text", None)
            if text:
                try:
                    return json.loads(text)
                except ValueError:
                    return {"result": text}
    return {"result": str(result)}


async def _call(tool_name: str, params: dict) -> dict:
    async with _make_client() as client:
        return _unwrap_result(await client.call_tool(tool_name, params))


def call_mcp_tool(tool_name: str, params: dict) -> dict:
    """Call an MCP server tool from synchronous tool code.

    Safe whether or not an event loop is already running in this thread:
    Strands may invoke tools from inside its own loop, where a bare
    asyncio.run() raises RuntimeError.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_call(tool_name, params))
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, _call(tool_name, params)).result()
