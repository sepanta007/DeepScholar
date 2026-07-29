"""FastMCP entry point — registers every DeepScholar tool for the agent loop."""
import logging

from fastmcp import FastMCP

from src.mcp_server import (
    tools_citations,
    tools_export,
    tools_pdf,
    tools_rag,
    tools_search,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

mcp = FastMCP("DeepScholar")

# --- Search tools ---------------------------------------------------------
mcp.tool(tools_search.arxiv_search)
mcp.tool(tools_search.web_search)
mcp.tool(tools_search.watch_topic)

# --- PDF pipeline tools -----------------------------------------------------
mcp.tool(tools_pdf.download_pdf)
mcp.tool(tools_pdf.read_pdf)
mcp.tool(tools_pdf.extract_metadata)

# --- RAG tools --------------------------------------------------------------
mcp.tool(tools_rag.rag_ingest)
mcp.tool(tools_rag.rag_query)
mcp.tool(tools_rag.compare_methods)

# --- Citation tools ----------------------------------------------------------
mcp.tool(tools_citations.extract_references)
mcp.tool(tools_citations.citation_graph)

# --- Export tools -------------------------------------------------------------
mcp.tool(tools_export.recommend_papers)
mcp.tool(tools_export.export_report)


if __name__ == "__main__":
    logger.info("Starting DeepScholar MCP server...")
    mcp.run()
