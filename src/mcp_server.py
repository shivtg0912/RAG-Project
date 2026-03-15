"""
MCP Server exposing the AOSP RAG Pipeline to compatible clients (like Cline).
"""
import logging
from mcp.server.fastmcp import FastMCP

from .embedder import OllamaEmbedder
from .vector_store import VectorStore
from .retriever import HybridRetriever
from .rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)

# Initialize MCP Server
mcp = FastMCP("AOSP_RAG_Server")

# Global pipeline instance (initialized lazily or on startup)
_pipeline = None

def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        logger.info("Initializing RAG pipeline for MCP server...")
        embedder = OllamaEmbedder()
        store = VectorStore()
        if store.count() == 0:
            logger.warning("Vector store is empty! Searches will not return results until documents are embedded.")
        retriever = HybridRetriever(vector_store=store, embedder=embedder)
        _pipeline = RAGPipeline(retriever=retriever, embedder=embedder)
        logger.info("RAG pipeline initialized successfully.")
    return _pipeline

@mcp.tool()
def query_aosp_docs(question: str) -> str:
    """
    Query the Android Open Source Project (AOSP) documentation.
    
    This tool performs a semantic search over the embedded AOSP docs and
    uses an LLM to generate a precise answer based on the retrieved context.
    
    Args:
        question: The natural-language question you want to ask about Android development, architecture, or tools.
        
    Returns:
        The generated answer string from the RAG pipeline.
    """
    try:
        pipeline = get_pipeline()
        logger.info(f"Incoming query via MCP: {question}")
        # Stream=False since MCP tools typically return the final string to the client.
        response = pipeline.query(question=question, stream=False)
        return response
    except Exception as e:
        logger.error(f"Error querying AOSP docs: {e}")
        return f"Error: Failed to query AOSP docs. Details: {str(e)}"
