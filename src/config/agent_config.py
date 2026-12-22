"""Agent-side configuration (the MCP server has its own in mcp_server/config.py)."""
import os

MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://localhost:8000/mcp")
# Bearer token for the MCP server; must match the server's MCP_SERVER_TOKEN.
MCP_SERVER_TOKEN = os.getenv("MCP_SERVER_TOKEN") or None
# A mode solve takes ~12 s per eigen-solve at the default grid (two solves
# with the group index), so give tool calls room before timing out.
MCP_CLIENT_TIMEOUT_S = float(os.getenv("MCP_CLIENT_TIMEOUT_S", "300"))
DATASET_PATH = os.getenv("DATASET_PATH", "data/SiN_Photonic_Waveguide_Loss_Efficiency.csv")
MODEL_ARTIFACTS_PATH = os.getenv("MODEL_ARTIFACTS_PATH", "models/")
CHART_OUTPUT_DIR = os.getenv("CHART_OUTPUT_DIR", "output/charts")

# Knowledge base ingestion (src/knowledge_base/)
KB_OUTPUT_DIR = os.getenv("KB_OUTPUT_DIR", "output/knowledge_base")
KB_S3_BUCKET = os.getenv("KB_S3_BUCKET", "")
KB_S3_PREFIX = os.getenv("KB_S3_PREFIX", "knowledge-base/")
