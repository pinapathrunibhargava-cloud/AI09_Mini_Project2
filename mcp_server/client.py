"""Executable MCP Client communicating with Helpdesk MCP Server over stdio transport."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Dict, List, Optional

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

MINI_PROJECT_DIR = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = MINI_PROJECT_DIR / "mcp_server" / "server.py"
DEFAULT_DB_PATH = MINI_PROJECT_DIR / "outputs" / "helpdesk_tickets.db"


class HelpdeskMCPClient:
    """Client wrapper that connects to the Helpdesk MCP server via stdio (one-shot or persistent)."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._ready_event = threading.Event()
        self._stop_future: Optional[asyncio.Future[Any]] = None
        self._session: Optional[ClientSession] = None
        self._startup_error: Optional[BaseException] = None

    def _server_params(self) -> StdioServerParameters:
        env = dict(os.environ)
        env["HELPDESK_DB_PATH"] = str(self.db_path)
        env["PYTHONUNBUFFERED"] = "1"
        return StdioServerParameters(
            command=sys.executable,
            args=[str(SERVER_SCRIPT), "--db", str(self.db_path)],
            env=env,
        )

    @staticmethod
    def _parse_call_result(result: Any) -> Dict[str, Any]:
        sc = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
        if sc and isinstance(sc, dict):
            if list(sc.keys()) == ["result"] and isinstance(sc["result"], dict):
                return dict(sc["result"])
            return dict(sc)
        texts: List[str] = []
        for item in getattr(result, "content", []) or []:
            txt = getattr(item, "text", None)
            if txt:
                texts.append(txt)
        joined = "\n".join(texts).strip()
        if joined:
            try:
                parsed = json.loads(joined)
                if isinstance(parsed, dict):
                    return parsed
                return {"result": parsed}
            except json.JSONDecodeError:
                return {"raw_text": joined}
        is_err = bool(getattr(result, "is_error", getattr(result, "isError", False)))
        return {"isError": is_err}

    def __enter__(self) -> "HelpdeskMCPClient":
        self.open_session()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close_session()

    def open_session(self) -> None:
        """Keep a persistent stdio MCP session open in a background event loop."""
        if self._session is not None:
            return
        self._ready_event.clear()
        self._startup_error = None

        def _runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop

            async def _lifecycle() -> None:
                try:
                    async with stdio_client(self._server_params()) as (read_stream, write_stream):
                        async with ClientSession(read_stream, write_stream) as session:
                            await session.initialize()
                            self._session = session
                            self._stop_future = loop.create_future()
                            self._ready_event.set()
                            await self._stop_future
                except BaseException as exc:
                    self._startup_error = exc
                    self._ready_event.set()
                finally:
                    self._session = None

            loop.run_until_complete(_lifecycle())
            loop.close()

        self._thread = threading.Thread(target=_runner, daemon=True)
        self._thread.start()
        self._ready_event.wait(timeout=30.0)
        if self._startup_error is not None:
            raise RuntimeError(f"Failed to start MCP stdio session: {self._startup_error}")
        if self._session is None:
            raise TimeoutError("Timed out waiting for MCP stdio session initialization.")

    def close_session(self) -> None:
        if self._loop is not None and self._stop_future is not None:
            def _stop() -> None:
                if self._stop_future and not self._stop_future.done():
                    self._stop_future.set_result(None)
            self._loop.call_soon_threadsafe(_stop)
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        self._loop = None
        self._thread = None
        self._stop_future = None
        self._session = None

    async def list_tools_async(self) -> List[Dict[str, Any]]:
        async with stdio_client(self._server_params()) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools_resp = await session.list_tools()
                return [
                    {
                        "name": t.name,
                        "description": t.description or "",
                        "input_schema": getattr(t, "input_schema", getattr(t, "inputSchema", {})),
                    }
                    for t in tools_resp.tools
                ]

    async def call_tool_async(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        start = time.perf_counter()
        async with stdio_client(self._server_params()) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments=arguments)
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
                payload = self._parse_call_result(result)
                is_err = bool(getattr(result, "is_error", getattr(result, "isError", False)))
                return {
                    "tool_name": tool_name,
                    "mcp_transport": "stdio",
                    "is_error": is_err,
                    "mcp_roundtrip_ms": elapsed_ms,
                    "payload": payload,
                }

    def list_tools(self) -> List[Dict[str, Any]]:
        if self._session is not None and self._loop is not None:
            async def _list() -> List[Dict[str, Any]]:
                assert self._session is not None
                tools_resp = await self._session.list_tools()
                return [
                    {
                        "name": t.name,
                        "description": t.description or "",
                        "input_schema": getattr(t, "input_schema", getattr(t, "inputSchema", {})),
                    }
                    for t in tools_resp.tools
                ]

            fut: Future[List[Dict[str, Any]]] = asyncio.run_coroutine_threadsafe(_list(), self._loop)
            return fut.result(timeout=15.0)
        return asyncio.run(self.list_tools_async())

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if self._session is not None and self._loop is not None:
            async def _call() -> Dict[str, Any]:
                assert self._session is not None
                start = time.perf_counter()
                result = await self._session.call_tool(tool_name, arguments=arguments)
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
                payload = self._parse_call_result(result)
                is_err = bool(getattr(result, "is_error", getattr(result, "isError", False)))
                return {
                    "tool_name": tool_name,
                    "mcp_transport": "stdio-persistent",
                    "is_error": is_err,
                    "mcp_roundtrip_ms": elapsed_ms,
                    "payload": payload,
                }

            fut: Future[Dict[str, Any]] = asyncio.run_coroutine_threadsafe(_call(), self._loop)
            return fut.result(timeout=30.0)
        return asyncio.run(self.call_tool_async(tool_name, arguments))


def main() -> None:
    with HelpdeskMCPClient() as client:
        tools = client.list_tools()
        print(f"Discovered {len(tools)} MCP tools: {[t['name'] for t in tools]}")
        res = client.call_tool("check_ticket_status", {"ticket_id": "TCK-1001"})
        print("Sample MCP call (check_ticket_status TCK-1001):")
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
