"""Synchronous facade over four persistent FastMCP stdio sessions.

One background asyncio loop owns the sessions, so each server process (and the XGBoost
model inside the pricing server) is started once, not once per call.
"""
from __future__ import annotations

import asyncio
import atexit
import os
import sys
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

import config

log = config.setup_logger("mcp.bridge", "api.log")

SERVERS: dict[str, str] = {
    "pms": "pms_mcp.py",
    "pos_spa": "pos_spa_mcp.py",
    "weather_events": "weather_events_mcp.py",
    "ml_pricing": "ml_pricing_mcp.py",
}
CALL_TIMEOUT_S = 120
START_TIMEOUT_S = 300  # the pricing server trains its model on first start


class MCPBridge:
    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="mcp-bridge", daemon=True)
        self._thread.start()
        self._sessions: dict[str, tuple[Client, asyncio.Event, asyncio.Task]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        atexit.register(self.close)

    # ------------------------------------------------------------ session management
    async def _session(self, server: str) -> Client:
        lock = self._locks.setdefault(server, asyncio.Lock())
        async with lock:
            current = self._sessions.get(server)
            if current and not current[2].done():
                return current[0]
            config.ensure_dirs()
            script = config.ROOT / "mcp_servers" / SERVERS[server]
            transport = StdioTransport(command=sys.executable, args=[str(script)],
                                       env={**os.environ, "PYTHONFAULTHANDLER": "1"}, cwd=str(config.ROOT),
                                       log_file=config.LOGS_DIR / f"mcp_{server}_stderr.log")
            client = Client(transport, init_timeout=START_TIMEOUT_S)
            ready, stop = asyncio.Event(), asyncio.Event()
            failure: list[BaseException] = []

            async def hold() -> None:  # enter and exit the client in the same task
                try:
                    async with client:
                        ready.set()
                        await stop.wait()
                except BaseException as exc:  # surfaced to the waiting caller below
                    failure.append(exc)
                    ready.set()

            task = asyncio.create_task(hold())
            await ready.wait()
            if failure:
                raise RuntimeError(f"MCP server '{server}' failed to start: {failure[0]}")
            self._sessions[server] = (client, stop, task)
            return client

    async def _call(self, server: str, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        for attempt in (1, 2):
            client = await self._session(server)
            try:
                result = await client.call_tool(tool, args)
                break
            except Exception as exc:
                dead = "connection closed" in str(exc).lower() or not client.is_connected()
                if not dead:
                    raise
                await self._discard(server, client)
                # Safe to repeat: reads have no effect and postings are idempotent by offer_id.
                if attempt == 2:
                    raise
                log.warning("MCP server '%s' died during %s; restarting it", server, tool)
        data = result.structured_content
        if data is None:
            raise RuntimeError(f"{server}.{tool} returned no structured content")
        return {"server": server, "tool": tool, "args": args, "result": data,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1)}

    async def _discard(self, server: str, client: Client) -> None:
        current = self._sessions.get(server)
        if current and current[0] is client:  # another caller may already have replaced it
            del self._sessions[server]
            current[1].set()
            await asyncio.gather(current[2], return_exceptions=True)

    def _run(self, coroutine, timeout: float) -> Any:
        future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        try:
            return future.result(timeout)
        except FutureTimeout:
            future.cancel()
            raise RuntimeError("MCP call timed out") from None

    # ------------------------------------------------------------ public API
    def call(self, server: str, tool: str, /, **args: Any) -> dict[str, Any]:
        """Call one tool; returns {server, tool, args, result, latency_ms}."""
        return self._run(self._call(server, tool, args), START_TIMEOUT_S + CALL_TIMEOUT_S)

    def call_many(self, calls: list[tuple[str, str, dict[str, Any]]]) -> list[dict[str, Any]]:
        """Run several tool calls concurrently, preserving order."""
        async def gather() -> list[dict[str, Any]]:
            return list(await asyncio.gather(*(self._call(s, t, a) for s, t, a in calls)))

        return self._run(gather(), START_TIMEOUT_S + CALL_TIMEOUT_S)

    def ping(self) -> dict[str, dict[str, Any]]:
        async def one(server: str) -> dict[str, Any]:
            try:
                client = await self._session(server)
                tools = await asyncio.wait_for(client.list_tools(), 15)
                return {"reachable": True, "tools": [t.name for t in tools]}
            except Exception as exc:
                return {"reachable": False, "error": str(exc)[:200]}

        async def everything() -> dict[str, dict[str, Any]]:
            results = await asyncio.gather(*(one(s) for s in SERVERS))
            return dict(zip(SERVERS, results))

        return self._run(everything(), START_TIMEOUT_S)

    def close(self) -> None:
        if not self._thread.is_alive():
            return

        async def shutdown() -> None:
            for _, stop, _task in self._sessions.values():
                stop.set()
            await asyncio.gather(*(s[2] for s in self._sessions.values()), return_exceptions=True)
            self._sessions.clear()

        try:
            self._run(shutdown(), 20)
        except Exception as exc:
            log.warning("MCP shutdown: %s", exc)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)
