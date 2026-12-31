# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Synchronous client for MCP (Model Context Protocol) servers over Streamable HTTP.

Every call opens its own MCP session, so callers need no event loop and a client holds no connection.
"""

from __future__ import annotations

import asyncio
import socket
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Any
from urllib.parse import urlsplit

import gevent
import httpx2
from mcp import Client, types
from mcp.client import ClientRequestContext
from mcp.client.streamable_http import streamable_http_client

CONNECT_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class ToolResult:
    """The text a tool returned, and whether the tool reported an error."""

    text: str
    is_error: bool


class McpClient:
    """
    Calls an MCP server with a bearer token.

    confirm answers the server's confirmation requests: it gets the message and returns True to accept
    or False to decline. Accepting sets every boolean the request asks for. Without confirm the client does
    not advertise elicitation.
    """

    def __init__(
        self,
        url: str,
        token: str,
        *,
        confirm: Callable[[str], bool] | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.url = url
        self._token = token
        self._confirm = confirm
        self._timeout_s = timeout_s

    def __repr__(self) -> str:
        return f"McpClient(url={self.url!r})"

    def list_tools(self) -> list[types.Tool]:
        return self._run(lambda c: _all_pages(c.list_tools, "tools"))

    def list_resources(self) -> list[types.Resource]:
        return self._run(lambda c: _all_pages(c.list_resources, "resources"))

    def list_resource_templates(self) -> list[types.ResourceTemplate]:
        return self._run(lambda c: _all_pages(c.list_resource_templates, "resource_templates"))

    def list_prompts(self) -> list[types.Prompt]:
        return self._run(lambda c: _all_pages(c.list_prompts, "prompts"))

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        """Call a tool; a failure the tool reports is returned, a protocol error raises mcp.MCPError."""
        result = self._run(lambda c: c.call_tool(name, arguments or {}))
        return ToolResult(_text(result.content), bool(result.is_error))

    def read_resource(self, uri: str) -> str:
        """Text of a resource; a refused or unknown one raises mcp.MCPError."""
        return "".join(getattr(c, "text", "") for c in self._run(lambda c: c.read_resource(uri)).contents)

    def get_prompt(self, name: str, arguments: dict[str, str] | None = None) -> str:
        """Text of a prompt's messages."""
        return _text([m.content for m in self._run(lambda c: c.get_prompt(name, arguments or {})).messages])

    @cached_property
    def _addresses(self) -> list[tuple]:
        """The server's addresses, as getaddrinfo returns them."""
        url = urlsplit(self.url)
        port = url.port or (443 if url.scheme == "https" else 80)
        return socket.getaddrinfo(url.hostname, port, type=socket.SOCK_STREAM)

    def _run[T](self, operation: Callable[[Client], Awaitable[T]]) -> T:
        addresses = self._addresses

        async def resolved(*_args: Any, **_kwargs: Any) -> list[tuple]:
            return addresses

        async def outcome() -> tuple[T | None, BaseException | None]:
            # asyncio looks names up in another thread, which hangs here once gevent has patched threading.
            asyncio.get_running_loop().getaddrinfo = resolved
            try:
                return await self._connected(operation), None
            except Exception as exc:
                return None, _root_error(exc)

        # A real thread: the caller's may already run an event loop, as Playwright's sync API does.
        result, error = gevent.get_hub().threadpool.apply(asyncio.run, (outcome(),))
        if error is not None:
            raise error
        return result

    async def _connected[T](self, operation: Callable[[Client], Awaitable[T]]) -> T:
        timeout = httpx2.Timeout(self._timeout_s, connect=CONNECT_TIMEOUT_S)
        async with httpx2.AsyncClient(headers={"Authorization": f"Bearer {self._token}"}, timeout=timeout) as http:
            # Servers can only ask for confirmation in a handshake session, which "legacy" selects.
            async with Client(
                streamable_http_client(self.url, http_client=http),
                mode="legacy",
                read_timeout_seconds=self._timeout_s,
                elicitation_callback=self._answer if self._confirm else None,
            ) as client:
                return await operation(client)

    async def _answer(self, _context: ClientRequestContext, params: types.ElicitRequestParams) -> types.ElicitResult:
        if not self._confirm(params.message):
            return types.ElicitResult(action="decline")
        fields = getattr(params, "requested_schema", {}).get("properties", {})
        ticked = {name: True for name, field in fields.items() if field.get("type") == "boolean"}
        return types.ElicitResult(action="accept", content=ticked)


def _root_error(error: BaseException) -> BaseException:
    """The error inside the task groups the SDK wraps a failure in."""
    while len(nested := getattr(error, "exceptions", ())) == 1:
        error = nested[0]
    return error


async def _all_pages(list_page: Callable[..., Awaitable[Any]], field: str) -> list[Any]:
    items: list[Any] = []
    cursor = None
    while True:
        page = await list_page(cursor=cursor)
        items += getattr(page, field)
        cursor = page.next_cursor
        if not cursor:
            return items


def _text(content: list[Any]) -> str:
    return "".join(block.text for block in content if isinstance(block, types.TextContent))
