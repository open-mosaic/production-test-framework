# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for mcp_client module."""

import asyncio
import multiprocessing
import socket
import subprocess
import sys

import httpx2
import pytest
import requests
from mcp import MCPError
from mcp.server.mcpserver import Context, MCPServer
from pydantic import BaseModel

from production_test_framework.helper import poll_until
from production_test_framework.mcp_client import McpClient, _all_pages

TOKEN = "unit-test-token"


class _Approval(BaseModel):
    approved: bool


def _require_token(app):
    """Wrap an ASGI app so it refuses requests without TOKEN."""

    async def guarded(scope, receive, send):
        if scope["type"] == "http" and dict(scope["headers"]).get(b"authorization") != f"Bearer {TOKEN}".encode():
            await send({"type": "http.response.start", "status": 401, "headers": []})
            await send({"type": "http.response.body", "body": b""})
            return
        await app(scope, receive, send)

    return guarded


def _serve(port: int) -> None:
    import uvicorn

    server = MCPServer("unit-test")

    @server.tool()
    def echo(text: str) -> str:
        return text

    @server.tool()
    def fail() -> str:
        raise ValueError("tool broke")

    @server.tool()
    async def wipe(ctx: Context) -> str:
        answer = await ctx.elicit("Wipe the disk?", _Approval)
        return "wiped" if answer.action == "accept" and answer.data.approved else "kept"

    @server.resource("test://greeting")
    def greeting() -> str:
        return "hello"

    @server.resource("test://greeting/{name}")
    def greeting_for(name: str) -> str:
        return f"hello {name}"

    @server.prompt()
    def ask_about(topic: str) -> str:
        return f"Tell me about {topic}"

    uvicorn.run(_require_token(server.streamable_http_app()), host="127.0.0.1", port=port, log_level="error")


@pytest.fixture(scope="module")
def url():
    """URL of an MCP server in its own process, by host name so clients have to look it up."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    process = multiprocessing.get_context("spawn").Process(target=_serve, args=(port,), daemon=True)
    process.start()

    def answers() -> bool:
        try:
            return requests.get(f"http://127.0.0.1:{port}/mcp", timeout=2).status_code == 401
        except requests.ConnectionError:
            return False

    try:
        assert poll_until(answers, timeout=30), "the test MCP server did not start"
        yield f"http://localhost:{port}/mcp"
    finally:
        process.terminate()
        process.join(10)


@pytest.fixture
def client(url):
    return McpClient(url, TOKEN)


class TestMcpClient:
    """Tests for McpClient."""

    def test_lists_what_the_server_offers(self, client):
        assert {t.name for t in client.list_tools()} == {"echo", "fail", "wipe"}
        assert [str(r.uri) for r in client.list_resources()] == ["test://greeting"]
        assert [t.uri_template for t in client.list_resource_templates()] == ["test://greeting/{name}"]
        assert [p.name for p in client.list_prompts()] == ["ask_about"]

    def test_call_tool_returns_text(self, client):
        result = client.call_tool("echo", {"text": "hi"})
        assert (result.text, result.is_error) == ("hi", False)

    def test_tool_failure_is_returned(self, client):
        result = client.call_tool("fail")
        assert result.is_error and "fail" in result.text

    def test_reads_resource_and_prompt(self, client):
        assert client.read_resource("test://greeting/ada") == "hello ada"
        assert client.get_prompt("ask_about", {"topic": "rain"}) == "Tell me about rain"

    def test_unknown_resource_raises_the_server_error(self, client):
        with pytest.raises(MCPError):
            client.read_resource("test://missing")

    @pytest.mark.parametrize(("accept", "outcome"), [(True, "wiped"), (False, "kept")])
    def test_confirm_answers_the_server(self, url, accept, outcome):
        messages = []
        client = McpClient(url, TOKEN, confirm=lambda message: messages.append(message) or accept)
        assert client.call_tool("wipe").text == outcome
        assert messages == ["Wipe the disk?"]

    def test_without_confirm_the_server_cannot_ask(self, client):
        try:
            assert client.call_tool("wipe").is_error
        except MCPError as exc:
            assert "licit" in str(exc)

    def test_wrong_token_fails(self, url):
        with pytest.raises((MCPError, httpx2.HTTPStatusError)):
            McpClient(url, "wrong").list_tools()

    def test_unreachable_server_raises_the_connection_error(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            closed = f"http://127.0.0.1:{s.getsockname()[1]}/mcp"
        with pytest.raises(httpx2.ConnectError):
            McpClient(closed, TOKEN).list_tools()

    def test_works_inside_a_running_event_loop(self, client):
        async def call():
            return client.call_tool("echo", {"text": "hi"}).text

        assert asyncio.run(call()) == "hi"

    def test_reaches_a_host_name_when_gevent_has_patched_threads(self, url):
        script = (
            "from gevent import monkey; monkey.patch_all()\n"
            "import sys\n"
            "from production_test_framework.mcp_client import McpClient\n"
            "print(McpClient(sys.argv[1], sys.argv[2]).call_tool('echo', {'text': 'hi'}).text)\n"
        )
        run = subprocess.run([sys.executable, "-c", script, url, TOKEN], capture_output=True, text=True, timeout=60)
        assert run.returncode == 0, run.stderr[-2000:]
        assert run.stdout.strip() == "hi"

    def test_repr_hides_the_token(self, client):
        assert TOKEN not in repr(client)


def test_all_pages_follows_the_cursor():
    class Page:
        def __init__(self, tools, next_cursor):
            self.tools, self.next_cursor = tools, next_cursor

    pages = {None: Page(["a"], "2"), "2": Page(["b"], None)}

    async def list_page(cursor):
        return pages[cursor]

    assert asyncio.run(_all_pages(list_page, "tools")) == ["a", "b"]
