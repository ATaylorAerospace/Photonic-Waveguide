"""Amazon Bedrock AgentCore Runtime entrypoint for the coordinator agent.

AgentCore Runtime talks to an agent over HTTP on port 8080: ``POST
/invocations`` with a JSON payload and ``GET /ping`` for health checks.
``BedrockAgentCoreApp`` serves both; the handler below maps the payload onto
the coordinator agent.

Run locally with ``python -m src.agents.agentcore_app`` and call it with::

    curl -X POST http://localhost:8080/invocations \\
         -H 'Content-Type: application/json' \\
         -d '{"prompt": "What is n_eff for a 1.5um x 400nm SiN waveguide?"}'

The agent reaches the physics tools at ``MCP_SERVER_URL``, so the MCP server
must be deployed somewhere the runtime can reach.
"""
from functools import lru_cache

from bedrock_agentcore.runtime import BedrockAgentCoreApp

app = BedrockAgentCoreApp()


@lru_cache(maxsize=1)
def _agent():
    # Built on the first invocation, not at import: creating the agent needs
    # AWS credentials, and the runtime's health check must pass without them.
    from src.agents.photonic_agent import create_coordinator_agent

    return create_coordinator_agent()


@app.entrypoint
def invoke(payload: dict) -> dict:
    """Answer one request: ``{"prompt": "..."}`` in, ``{"result": "..."}`` out.

    AgentCore Runtime gives every session its own isolated instance of this
    process, so the one cached agent holds exactly one session's conversation.
    """
    prompt = payload.get("prompt") if isinstance(payload, dict) else None
    if not isinstance(prompt, str) or not prompt.strip():
        return {"error": 'Request payload must be a JSON object with a non-empty "prompt" string.'}
    return {"result": str(_agent()(prompt.strip()))}


if __name__ == "__main__":
    app.run()
