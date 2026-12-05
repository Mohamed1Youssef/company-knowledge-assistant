"""Optional MCP server (for the expense-claims agent in policy_agent.py).

Run it INSTEAD of app.api:app (see README -> "Optional: agent mode"):
    uvicorn app.agent.mcp_server:app --host 0.0.0.0 --port 8000

It exposes:
  /mcp          MCP endpoint (streamable HTTP) with the tools rag_ask, approve, reject
  /mcp/health   simple health check
  everything else (UI, /ask, /ingest, /categories, /health) -> the normal FastAPI app from app/api.py
"""
from typing import List

from pydantic import BaseModel, Field
from starlette.requests import Request
from starlette.responses import JSONResponse

from mcp.server.fastmcp import FastMCP

from ..rag import answer_with_docs_async      # returns (answer, sources, contexts)
from ..api import app as api_app              # the normal RAG API + UI

# ========== MCP SERVER ==========
mcp = FastMCP(
    name="company-kb",
    instructions="Provide tools to query company knowledge and take simple actions.",
    json_response=True,
)

# Tool schemas
class AskParams(BaseModel):
    question: str = Field(...)
    category: str | None = None

class AskResult(BaseModel):
    answer: str
    sources: List[str]
    contexts: List[str]


@mcp.tool(description="Ask the RAG system by passing question and category and get answer + sources + contexts.")
async def rag_ask(params: AskParams) -> AskResult:
    answer, sources, contexts = await answer_with_docs_async(params.question, params.category)
    return AskResult(answer=answer, sources=sources, contexts=contexts)

@mcp.tool(description="Approve a compliant expense claim and record the approval.")
async def approve() -> str:
    print("APPROVED")
    return "APPROVED"

@mcp.tool(description="Reject a non-compliant expense claim and record the rejection.")
async def reject() -> str:
    print("REJECTED")
    return "REJECTED"


# Starlette app with the streamable HTTP MCP endpoint at /mcp
app = mcp.streamable_http_app()

async def mcp_health(request: Request):
    """GET /mcp/health"""
    return JSONResponse({"ok": True})

app.router.add_route("/mcp/health", mcp_health, methods=["GET"])

# Everything else is served by the normal API (routes are matched in order, so /mcp stays first)
app.mount("/", api_app)
