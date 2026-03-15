#!/usr/bin/env python3
"""
scripts/run_mcp.py
------------------
Starts the FastMCP server for the AOSP RAG pipeline.
This uses stdio transport, which is the standard way MCP tools like Cline connect.
"""
import sys
from pathlib import Path

# Add project root to sys.path so 'src' can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.mcp_server import mcp

def main():
    # FastMCP automatically handles stdio running when calling .run()
    # It will listen on stdin/stdout for MCP JSON-RPC messages.
    mcp.run()

if __name__ == "__main__":
    main()
