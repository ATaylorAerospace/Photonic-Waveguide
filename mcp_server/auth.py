"""Optional bearer-token authentication for the MCP server.

The server exposes compute-heavy tools and writes files, so when it is
reachable beyond loopback it should not accept anonymous requests. Setting
MCP_SERVER_TOKEN turns on a static bearer token that every client must
present; the agent-side MCP client reads the same variable.
"""
import logging

from fastmcp.server.auth.providers.jwt import StaticTokenVerifier

logger = logging.getLogger(__name__)

TOKEN_CLIENT_ID = "photonic-agent"


def build_auth(token: str | None) -> StaticTokenVerifier | None:
    """Return an auth provider that accepts exactly `token`, or None for an open server."""
    if not token:
        logger.warning(
            "[auth] MCP_SERVER_TOKEN is not set; the server accepts unauthenticated "
            "requests. Keep MCP_SERVER_HOST on loopback or set a token."
        )
        return None
    return StaticTokenVerifier(
        tokens={token: {"client_id": TOKEN_CLIENT_ID, "scopes": ["tools"]}}
    )
