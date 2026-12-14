"""Real Model Context Protocol (MCP) Helpdesk Server using mcp 2.x MCPServer over stdio."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict

from mcp.server.mcpserver import MCPServer

MINI_PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(MINI_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(MINI_PROJECT_DIR))

from mcp_server.database import DEFAULT_DB_PATH, HelpdeskDatabase  # noqa: E402


def create_helpdesk_mcp_server(db_path: Path = DEFAULT_DB_PATH) -> MCPServer:
    """Create and configure an MCPServer exposing 5 SQLite/KB helpdesk tools."""
    db = HelpdeskDatabase(db_path=db_path)
    server = MCPServer(
        name="helpdesk-mcp-server",
        instructions="Helpdesk Knowledge Base and Support Ticket MCP Server.",
    )

    @server.tool()
    def search_kb(query: str, top_k: int = 3) -> Dict[str, Any]:
        """Search internal helpdesk knowledge-base articles for troubleshooting or policy answers."""
        return db.search_kb(query=query, top_k=top_k)

    @server.tool()
    def get_ticket_details(ticket_id: str) -> Dict[str, Any]:
        """Retrieve full details for a support ticket by ticket_id (e.g., TCK-1001)."""
        return db.get_ticket_details(ticket_id=ticket_id)

    @server.tool()
    def create_support_ticket(
        customer_email: str,
        subject: str,
        description: str,
        priority: str = "P3",
    ) -> Dict[str, Any]:
        """Create a new helpdesk support ticket in SQLite storage."""
        return db.create_support_ticket(
            customer_email=customer_email,
            subject=subject,
            description=description,
            priority=priority,
        )

    @server.tool()
    def update_ticket_status(
        ticket_id: str,
        new_status: str,
        resolution_note: str = "",
    ) -> Dict[str, Any]:
        """Update an existing ticket status (open, in_progress, resolved, closed) and optional note."""
        return db.update_ticket_status(
            ticket_id=ticket_id,
            new_status=new_status,
            resolution_note=resolution_note,
        )

    @server.tool()
    def check_ticket_status(ticket_id: str) -> Dict[str, Any]:
        """Check the current status and SLA target for a support ticket."""
        return db.check_ticket_status(ticket_id=ticket_id)

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Helpdesk MCP Server (stdio)")
    parser.add_argument(
        "--db",
        default=os.getenv("HELPDESK_DB_PATH", str(DEFAULT_DB_PATH)),
        help="Path to SQLite ticket database.",
    )
    args = parser.parse_args()
    mcp_server = create_helpdesk_mcp_server(db_path=Path(args.db))
    mcp_server.run(transport="stdio")


if __name__ == "__main__":
    main()

