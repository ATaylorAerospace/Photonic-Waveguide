#!/bin/bash
# Deploy the coordinator agent to Amazon Bedrock AgentCore Runtime.
#
# Usage: scripts/deploy_agentcore.sh [--local]
#   --local   build and run the runtime container on this machine (needs Docker)
#
# Uses the `agentcore` command from the bedrock-agentcore-starter-toolkit
# package (pip install bedrock-agentcore-starter-toolkit). The first run
# configures the deployment interactively and writes .bedrock_agentcore.yaml.
#
# The deployed agent calls the physics tools at MCP_SERVER_URL, so the MCP
# server must be running somewhere the runtime can reach.
set -euo pipefail

cd "$(dirname "$0")/.."

ENTRYPOINT="src/agents/agentcore_app.py"

if ! command -v agentcore >/dev/null 2>&1; then
  echo "The 'agentcore' command was not found." >&2
  echo "Install it with: pip install bedrock-agentcore-starter-toolkit" >&2
  exit 1
fi

if [ ! -f .bedrock_agentcore.yaml ]; then
  echo "Configuring AgentCore deployment for ${ENTRYPOINT}..."
  agentcore configure --entrypoint "$ENTRYPOINT" --requirements-file requirements.txt
fi

echo "Deploying to AgentCore..."
agentcore deploy "$@"
