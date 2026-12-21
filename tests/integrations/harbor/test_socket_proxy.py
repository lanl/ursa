"""Transport and policy tests for Harbor's Unix-socket network proxy."""

import asyncio
import gzip
import hashlib
import io
import ipaddress
import os
import socket
import struct
import sys
import tarfile
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote, urlsplit

import httpx
import pytest
from aiohttp import web

from ursa.integrations.harbor import UrsaHarborAgent, network_proxy
from ursa.integrations.harbor.network_proxy import (
    HostProxy,
    SocksProxy,
    authority,
    bridge_server,
    destination,
    host_server,
)

pytestmark = pytest.mark.skipif(
    not hasattr(socket, "AF_UNIX") or os.name == "nt",
    reason="Proxy requires Unix sockets and permissions",
)


@pytest.fixture
def tmp_path():
    # macOS's default pytest paths can exceed AF_UNIX's path length limit.
    with TemporaryDirectory(prefix="ursa-proxy-", dir="/tmp") as directory:
        yield Path(directory)


@asynccontextmanager
async def upstream(handler):
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        await runner.cleanup()


@asynccontextmanager
async def proxy(tmp_path, *, allowed_hosts=("127.0.0.1",), upstream_proxy=None):
    directory = tmp_path / "proxy"
    directory.mkdir(mode=0o700)
    path = directory / "proxy.sock"
    async with (
        host_server(path, allowed_hosts, upstream_proxy=upstream_proxy),
        bridge_server(path, 0) as server,
    ):
        assert path.stat().st_mode & 0o777 == 0o600
        yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    assert not path.exists()


@pytest.mark.parametrize(
    "rule",
    [
        "example.com",
        "*.example.com:443",
        "http://example.com:80",
        "user@example.com:443",
        "example.com:443/path",
        "example.com:0",
        "example.com:65536",
        ".:443",
    ],
)
def test_invalid_allowlist_rule(rule):
    with pytest.raises(ValueError):
        authority(rule)


def test_exact_normalized_destinations():
    assert authority("EXAMPLE.com.:443") == ("example.com", 443)
    assert authority("[::1]:8080") == ("::1", 8080)
    assert destination("https://example.com/v1") == ("example.com", 443)
    with pytest.raises(ValueError):
        destination("http://example.com:0/")


async def test_requests_forward_streamed_body_and_errors(tmp_path):
    async def echo(request):
        assert request.headers.get("X-Remove") is None
        assert request.headers["Authorization"] == "Bearer local-test"
        return web.Response(
            status=429,
            body=await request.read(),
            headers={"Retry-After": "2", "X-Upstream-Host": request.host},
        )

    async def chunks():
        yield b'{"messages":['
        yield b'{"role":"user","content":"hello"}]}'

    async with upstream(echo) as origin, proxy(tmp_path) as url:
        async with httpx.AsyncClient(proxy=url, trust_env=False) as client:
            response = await client.post(
                origin + "/v1/chat/completions",
                content=chunks(),
                headers={
                    "Host": "not-allowed.example",
                    "Connection": "X-Remove",
                    "X-Remove": "ignored",
                    "Authorization": "Bearer local-test",
                },
            )
        assert response.status_code == 429
        assert response.headers["retry-after"] == "2"
        assert response.headers["x-upstream-host"] == origin.removeprefix(
            "http://"
        )
        assert response.json()["messages"][0]["content"] == "hello"


async def test_client_can_wait_for_continue_before_uploading(tmp_path):
    async def echo(request):
        return web.Response(body=await request.read())

    async with upstream(echo) as origin, proxy(tmp_path) as url:
        reader, writer = await asyncio.open_connection(*destination(url))
        try:
            async with asyncio.timeout(5):
                writer.write(
                    f"POST {origin}/upload HTTP/1.1\r\nHost: localhost\r\n"
                    "Expect: 100-continue\r\nContent-Length: 4\r\n\r\n".encode()
                )
                await writer.drain()
                interim = await reader.readuntil(b"\r\n\r\n")
                assert interim.split()[1] == b"100"
                writer.write(b"data")
                await writer.drain()
                response = await reader.readuntil(b"\r\n\r\n")
                assert response.split()[1] == b"200"
                assert await reader.readexactly(4) == b"data"
        finally:
            writer.close()
            await writer.wait_closed()


async def test_sse_is_delivered_before_upstream_finishes(tmp_path):
    release = asyncio.Event()

    async def stream(request):
        response = web.StreamResponse(
            headers={"Content-Type": "text/event-stream"}
        )
        await response.prepare(request)
        await response.write(b'data: {"delta":"hello"}\n\n')
        await release.wait()
        await response.write(b"data: [DONE]\n\n")
        return response

    async with (
        upstream(stream) as origin,
        proxy(tmp_path) as url,
    ):
        try:
            async with httpx.AsyncClient(proxy=url, trust_env=False) as client:
                async with client.stream(
                    "GET", origin + "/v1/chat/completions"
                ) as response:
                    lines = response.aiter_lines()
                    assert (
                        await asyncio.wait_for(anext(lines), 2)
                        == 'data: {"delta":"hello"}'
                    )
                    release.set()
                    assert "data: [DONE]" in [line async for line in lines]
        finally:
            release.set()


async def test_forward_proxy_allowlist_and_redirects(tmp_path):
    contacted = []

    async def allowed(request):
        contacted.append(request.path)
        return web.Response(
            status=302, headers={"Location": "http://blocked.invalid/"}
        )

    async with (
        upstream(allowed) as origin,
        proxy(tmp_path) as url,
    ):
        async with httpx.AsyncClient(proxy=url, trust_env=False) as client:
            response = await client.get(origin + "/redirect")
            assert response.status_code == 302
            response = await client.get(
                origin + "/redirect", follow_redirects=True
            )
            assert response.status_code == 403
            assert (
                await client.head("http://blocked.invalid/")
            ).status_code == 403
            assert (await client.get("http://localhost:1/")).status_code == 403
        assert contacted == ["/redirect", "/redirect"]


async def test_connect_tunnel_denies_other_hosts_and_handles_half_close(
    tmp_path,
):
    async def echo(reader, writer):
        writer.write((await reader.read()).upper())
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    server = await asyncio.start_server(echo, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with server, proxy(tmp_path) as url:
        for host, status in [("localhost", b"403"), ("127.0.0.1", b"200")]:
            reader, writer = await asyncio.open_connection(*destination(url))
            writer.write(
                f"CONNECT {host}:{port} HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n\r\n".encode()
            )
            await writer.drain()
            headers = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 2)
            assert status in headers.split(b"\r\n")[0]
            if status == b"200":
                writer.write(b"hello")
                await writer.drain()
                writer.write_eof()
                assert await asyncio.wait_for(reader.read(), 2) == b"HELLO"
            writer.close()
            await writer.wait_closed()


async def test_host_refuses_open_directory_and_existing_socket(tmp_path):
    directory = tmp_path / "shared"
    directory.mkdir(mode=0o755)
    with pytest.raises(ValueError, match="0700"):
        async with host_server(directory / "proxy.sock", ["example.com"]):
            pytest.fail("Should not expose proxy through an open directory")
    directory.chmod(0o700)
    path = directory / "proxy.sock"
    async with host_server(path, ["example.com"]):
        with pytest.raises(FileExistsError):
            async with host_server(path, ["example.com"]):
                pytest.fail("Should not replace a live socket")


@pytest.mark.parametrize(
    "host, allowed",
    [
        ("example.com", True),
        ("sub.example.com", False),
        ("one.allowed.com", True),
        ("nested.one.allowed.com", True),
        ("allowed.com", False),
        ("notallowed.com", False),
        ("one.allowed.com.bad", False),
        ("127.0.0.1", True),
        ("::1", True),
        ("127.0.0.2", False),
    ],
)
def test_harbor_host_rules_allow_all_ports(host, allowed):
    policy = HostProxy(
        None, ["example.com", "*.allowed.com", "127.0.0.1", "::1"]
    )
    for port in (1, 80, 443, 65535):
        assert policy.permits((host, port)) is allowed


async def test_empty_allowlist_denies_every_destination(tmp_path):
    async with proxy(tmp_path, allowed_hosts=[]) as url:
        async with httpx.AsyncClient(proxy=url, trust_env=False) as client:
            assert (await client.get("http://localhost/")).status_code == 403


@pytest.mark.parametrize("stop_bridge", [False, True])
async def test_stopping_proxy_revokes_existing_tunnel(tmp_path, stop_bridge):
    connected = asyncio.Event()
    disconnected = asyncio.Event()

    async def peer(reader, writer):
        connected.set()
        try:
            assert await reader.read() == b""
        finally:
            writer.close()
            await writer.wait_closed()
            disconnected.set()

    server = await asyncio.start_server(peer, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with server, AsyncExitStack() as host, AsyncExitStack() as bridge:
        path = tmp_path / "host.sock"
        await host.enter_async_context(host_server(path, ["127.0.0.1"]))
        listener = await bridge.enter_async_context(bridge_server(path))
        reader, writer = await asyncio.open_connection(
            *listener.sockets[0].getsockname()
        )
        writer.write(
            f"CONNECT 127.0.0.1:{port} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode()
        )
        await writer.drain()
        assert b"200" in await asyncio.wait_for(
            reader.readuntil(b"\r\n\r\n"), 2
        )
        await asyncio.wait_for(connected.wait(), 2)
        await asyncio.wait_for((bridge if stop_bridge else host).aclose(), 2)
        assert await asyncio.wait_for(reader.read(), 2) == b""
        await asyncio.wait_for(disconnected.wait(), 2)
        writer.close()
        await writer.wait_closed()


async def test_forwarding_does_not_add_cookies_or_content_negotiation(tmp_path):
    requests = []

    async def endpoint(request):
        requests.append(dict(request.headers))
        return web.Response(
            text="ok", headers={"Set-Cookie": "session=first; Path=/"}
        )

    async with upstream(endpoint) as origin, proxy(tmp_path) as url:
        for extra in (
            "",
            "",
            "Cookie: session=explicit\r\nAccept-Encoding: identity\r\n",
        ):
            reader, writer = await asyncio.open_connection(*destination(url))
            writer.write(
                f"GET {origin}/ HTTP/1.1\r\nHost: localhost\r\n{extra}\r\n".encode()
            )
            await writer.drain()
            assert (
                b"200"
                in (await asyncio.wait_for(reader.read(), 2)).split(b"\r\n", 1)[
                    0
                ]
            )
            writer.close()
            await writer.wait_closed()
    for request in requests[:2]:
        assert "Cookie" not in request
        assert "Accept-Encoding" not in request
        assert "User-Agent" not in request
    assert requests[2]["Cookie"] == "session=explicit"
    assert requests[2]["Accept-Encoding"] == "identity"


@pytest.mark.parametrize("stop_bridge", [False, True])
async def test_shutdown_aborts_output_when_client_stops_reading(
    tmp_path, stop_bridge
):
    async def large_response(request):
        response = web.StreamResponse()
        await response.prepare(request)
        try:
            for _ in range(2000):
                await response.write(b"x" * 65536)
        except ConnectionError:
            pass
        return response

    async with (
        upstream(large_response) as origin,
        AsyncExitStack() as host,
        AsyncExitStack() as bridge,
    ):
        path = tmp_path / "host.sock"
        await host.enter_async_context(host_server(path, ["127.0.0.1"]))
        if stop_bridge:
            listener = await bridge.enter_async_context(bridge_server(path))
            reader, writer = await asyncio.open_connection(
                *listener.sockets[0].getsockname(), limit=1
            )
        else:
            reader, writer = await asyncio.open_unix_connection(path, limit=1)
        try:
            writer.write(
                f"GET {origin}/ HTTP/1.1\r\nHost: localhost\r\n\r\n".encode()
            )
            await writer.drain()
            # Observe the response at the client. The upstream can block
            # after different amounts of data depending on OS buffer sizes.
            assert b"x" in await asyncio.wait_for(reader.readexactly(1024), 3)
            # Fill the peer's receive buffer, as well as StreamReader's buffer.
            await asyncio.sleep(0.1)
            await asyncio.wait_for(
                (bridge if stop_bridge else host).aclose(), 3
            )
        finally:
            writer.close()
            await writer.wait_closed()


@pytest.mark.parametrize("proxied", [False, True])
async def test_dedicated_model_forward_preserves_stream_bytes(
    tmp_path, proxied
):
    async def echo(reader, writer):
        try:
            writer.write((await reader.read()).upper())
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    peer = await asyncio.start_server(echo, "127.0.0.1", 0)
    endpoint = ("127.0.0.1", peer.sockets[0].getsockname()[1])
    target = f"{endpoint[0]}:{endpoint[1]}"
    path = tmp_path / "host.sock"
    local_targets = set()
    async with (
        peer,
        socks_server(reject=True) as (socks, calls),
        host_server(
            path,
            ["127.0.0.1"],
            upstream_proxy=socks if proxied else None,
            local_targets=local_targets,
        ),
        bridge_server(path, target=target) as bridge,
    ):
        # Model forwards are registered after the general proxy starts.
        local_targets.add(endpoint)
        reader, writer = await asyncio.open_connection(
            *bridge.sockets[0].getsockname()
        )
        writer.write(b"tls-or-http")
        await writer.drain()
        writer.write_eof()
        assert await asyncio.wait_for(reader.read(), 2) == b"TLS-OR-HTTP"
        writer.close()
        await writer.wait_closed()
        assert not any(calls)
        if proxied:
            local_targets.clear()
            reader, writer = await asyncio.open_connection(
                *bridge.sockets[0].getsockname()
            )
            writer.write(b"must-use-socks")
            await writer.drain()
            assert await asyncio.wait_for(reader.read(), 2) == b""
            writer.close()
            await writer.wait_closed()
            assert calls[-1] == endpoint


@asynccontextmanager
async def socks_server(
    *, auth=None, reject=False, fragment=False, stall=None, disconnected=None
):
    """SOCKS fixture resolves test-only names which the client cannot resolve."""
    calls, tasks = [], set()

    async def stall_until_disconnect(reader, stage):
        if stall != stage:
            return False
        assert await reader.read() == b""
        if disconnected is not None:
            disconnected.set()
        return True

    async def reply(writer, data):
        if fragment:
            for byte in data:
                writer.write(bytes([byte]))
                await writer.drain()
                await asyncio.sleep(0.001)
        else:
            writer.write(data)
            await writer.drain()

    async def copy(reader, writer):
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
        if writer.can_write_eof():
            writer.write_eof()

    async def handle(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        calls.append(None)
        peer_writer = None
        transfers = []
        try:
            version, count = await reader.readexactly(2)
            assert version == 5
            methods = await reader.readexactly(count)
            if await stall_until_disconnect(reader, "greeting"):
                return
            method = 2 if auth else 0
            assert method in methods
            await reply(writer, bytes([5, method]))
            if auth:
                version, length = await reader.readexactly(2)
                assert version == 1
                username = await reader.readexactly(length)
                password = await reader.readexactly(
                    (await reader.readexactly(1))[0]
                )
                valid = (username.decode(), password.decode()) == auth
                if await stall_until_disconnect(reader, "authentication"):
                    return
                await reply(writer, bytes([1, 0 if valid else 1]))
                if not valid:
                    return
            version, command, reserved, kind = await reader.readexactly(4)
            assert (version, command, reserved) == (5, 1, 0)
            if kind == 3:
                host = (
                    await reader.readexactly((await reader.readexactly(1))[0])
                ).decode()
            else:
                assert kind in (1, 4)
                host = str(
                    ipaddress.ip_address(
                        await reader.readexactly(4 if kind == 1 else 16)
                    )
                )
            port = int.from_bytes(await reader.readexactly(2), "big")
            calls.append((host, port))
            if await stall_until_disconnect(reader, "connect"):
                return
            if reject:
                await reply(writer, b"\x05\x05\x00\x01" + bytes(6))
                return
            peer_reader, peer_writer = await asyncio.open_connection(
                "127.0.0.1", port
            )
            await reply(writer, b"\x05\x00\x00\x01" + bytes(6))
            transfers = [
                asyncio.create_task(copy(reader, peer_writer)),
                asyncio.create_task(copy(peer_reader, writer)),
            ]
            await asyncio.gather(*transfers)
        except (OSError, asyncio.IncompleteReadError):
            pass
        finally:
            for transfer in transfers:
                transfer.cancel()
            await asyncio.gather(*transfers, return_exceptions=True)
            if peer_writer is not None:
                peer_writer.close()
            writer.close()
            tasks.discard(task)

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    credentials = (
        ""
        if auth is None
        else f"{quote(auth[0], safe='')}:{quote(auth[1], safe='')}@"
    )
    url = (
        f"socks5h://{credentials}127.0.0.1:{server.sockets[0].getsockname()[1]}"
    )
    try:
        yield url, calls
    finally:
        server.close()
        for task in tuple(tasks):
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await server.wait_closed()


@pytest.mark.parametrize("auth", [None, ("user@lab", "secret:password")])
@pytest.mark.parametrize("scheme", ["socks5", "socks5h"])
@pytest.mark.parametrize("allowed_hosts", [["only-at-proxy.invalid"], None])
@pytest.mark.parametrize("fragment", [False, True])
async def test_http_and_connect_use_upstream_socks_with_remote_dns(
    tmp_path, auth, scheme, allowed_hosts, fragment
):
    async def allowed(request):
        assert request.headers.get("Proxy-Authorization") is None
        return web.Response(text="via socks")

    async with (
        upstream(allowed) as origin,
        socks_server(auth=auth, fragment=fragment) as (socks, calls),
    ):
        socks = socks.replace("socks5h:", scheme + ":")
        port = destination(origin)[1]
        target = f"http://only-at-proxy.invalid:{port}/"
        async with proxy(
            tmp_path,
            allowed_hosts=allowed_hosts,
            upstream_proxy=socks,
        ) as url:
            async with httpx.AsyncClient(proxy=url, trust_env=False) as client:
                response = await client.get(target)
                assert (
                    response.status_code == 200 and response.text == "via socks"
                )
            reader, writer = await asyncio.open_connection(*destination(url))
            writer.write(
                f"CONNECT only-at-proxy.invalid:{port} HTTP/1.1\r\nHost: only-at-proxy.invalid\r\n\r\n".encode()
            )
            await writer.drain()
            assert b"200" in await asyncio.wait_for(
                reader.readuntil(b"\r\n\r\n"), 2
            )
            writer.write(
                b"GET / HTTP/1.1\r\nHost: only-at-proxy.invalid\r\nConnection: close\r\n\r\n"
            )
            await writer.drain()
            assert b"via socks" in await asyncio.wait_for(reader.read(), 2)
            writer.close()
            await writer.wait_closed()
        assert [call for call in calls if call] == [
            ("only-at-proxy.invalid", port)
        ] * 2


@pytest.mark.parametrize("reject", [False, True])
async def test_build_proxy_auth_remote_dns_and_cleanup(
    tmp_path, monkeypatch, reject
):
    async def origin(request):
        assert "Proxy-Authorization" not in request.headers
        return web.Response(text="build download")

    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("HTTPS_PROXY", "http://unreachable.invalid:1")
    async with (
        upstream(origin) as url,
        socks_server(
            auth=("host-user", "host-secret"), fragment=True, reject=reject
        ) as (socks, calls),
    ):
        monkeypatch.setenv("URSA_HARBOR_UPSTREAM_PROXY", socks)
        async with (
            network_proxy.build_environment(socks) as environment,
            network_proxy.build_environment(socks) as other,
        ):
            parsed = urlsplit(environment["HTTP_PROXY"])
            endpoint = (parsed.hostname, parsed.port)
            assert parsed.hostname == "127.0.0.1"
            assert environment["HTTPS_PROXY"] == environment["https_proxy"]
            assert (
                environment["NO_PROXY"]
                == environment["no_proxy"]
                == "localhost,127.0.0.1,::1"
            )
            assert "URSA_HARBOR_UPSTREAM_PROXY" not in environment
            assert "host-secret" not in environment["HTTPS_PROXY"]
            target = f"http://only-at-proxy.invalid:{destination(url)[1]}/"
            unauthenticated = f"http://{parsed.hostname}:{parsed.port}"
            assert environment["HTTP_PROXY"] != other["HTTP_PROXY"]
            for auth in (
                None,
                ("ursa", urlsplit(other["HTTP_PROXY"]).password),
            ):
                async with httpx.AsyncClient(
                    proxy=httpx.Proxy(unauthenticated, auth=auth),
                    trust_env=False,
                ) as client:
                    for method in ("GET", "HEAD", "CONNECT"):
                        response = await client.request(method, target)
                        assert (
                            response.status_code == 407 and not response.content
                        )
            assert not any(calls)
            async with httpx.AsyncClient(
                proxy=environment["HTTP_PROXY"], trust_env=False
            ) as client:
                response = await client.get(target)
                assert response.status_code == (502 if reject else 200)
                if not reject:
                    assert response.text == "build download"
            assert ("only-at-proxy.invalid", destination(url)[1]) in calls
        with pytest.raises(OSError):
            await asyncio.open_connection(*endpoint)
    assert os.environ["NO_PROXY"] == "*"
    assert os.environ["HTTPS_PROXY"] == "http://unreachable.invalid:1"


@pytest.mark.parametrize("build_proxy", [False, True])
async def test_startup_waits_for_delayed_proxy(
    tmp_path, monkeypatch, build_proxy
):
    monkeypatch.setenv("URSA_HARBOR_PROXY_WAIT_TIMEOUT", "3")
    started = asyncio.Event()

    async def build(url):
        context = (
            network_proxy.build_environment(url)
            if build_proxy
            else host_server(tmp_path / "host.sock", None, upstream_proxy=url)
        )
        async with context:
            started.set()

    async def accept(reader, writer):
        await network_proxy.close(writer)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        task = asyncio.create_task(build(f"socks5://127.0.0.1:{port}"))
        try:
            await asyncio.sleep(0.05)
            assert not started.is_set()
            async with await asyncio.start_server(accept, sock=listener):
                await asyncio.wait_for(task, 2)
            assert started.is_set()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize("build_proxy", [False, True])
async def test_proxy_wait_is_bounded_and_sanitized(
    tmp_path, monkeypatch, caplog, cancelled, build_proxy
):
    # Exercise retries as well as immediate cancellation. A down proxy
    # should produce one sanitized notice, not one per connection attempt.
    timeout = "2" if build_proxy and not cancelled else "0.1"
    monkeypatch.setenv("URSA_HARBOR_PROXY_WAIT_TIMEOUT", timeout)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

        async def build():
            url = f"socks5://user:private-password@127.0.0.1:{port}"
            context = (
                network_proxy.build_environment(url)
                if build_proxy
                else host_server(
                    tmp_path / "host.sock", None, upstream_proxy=url
                )
            )
            async with context:
                pytest.fail("Started without a proxy")

        task = asyncio.create_task(build())
        if cancelled:
            await asyncio.sleep(0.02)
            task.cancel()
        with pytest.raises(
            asyncio.CancelledError if cancelled else TimeoutError
        ) as error:
            await asyncio.wait_for(task, 10)
        if not cancelled:
            assert f"was not ready after {timeout}s" in str(error.value)
            assert caplog.text.count("Waiting up to") <= 1
        assert "private-password" not in str(error.value) + caplog.text


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "invalid"])
async def test_invalid_proxy_wait_timeout(monkeypatch, value):
    monkeypatch.setenv("URSA_HARBOR_PROXY_WAIT_TIMEOUT", value)
    with pytest.raises(ValueError, match="URSA_HARBOR_PROXY_WAIT_TIMEOUT"):
        async with network_proxy.build_environment("socks5://127.0.0.1:1080"):
            pytest.fail("Invalid deadline was accepted")


async def test_build_loopback_services_bypass_socks(monkeypatch):
    async def origin(request):
        return web.Response(text="local service")

    monkeypatch.setenv("NO_PROXY", "*")
    async with (
        upstream(origin) as url,
        socks_server(reject=True) as (socks, calls),
        network_proxy.build_environment(socks) as environment,
    ):
        # A real urllib subprocess honors the generated environment, like
        # Turing's ChromeDriver client. The rejecting SOCKS server must not see it.
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import sys, urllib.request; print(urllib.request.urlopen(sys.argv[1]).read().decode())",
            url,
            env=environment,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(process.communicate(), 5)
        assert process.returncode == 0, stderr.decode()
        assert stdout.strip() == b"local service"
        assert not any(calls)
    assert os.environ["NO_PROXY"] == "*"


@pytest.mark.parametrize(
    "machine, architecture", [("x86_64", "x86_64"), ("arm64", "aarch64")]
)
async def test_ursa_host_download_and_wheel_build_use_socks(
    tmp_path, monkeypatch, machine, architecture
):
    from ursa.integrations import harbor

    content = b"verified uv binary"
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as bundle:
        member = tarfile.TarInfo("release/uv")
        member.size = len(content)
        bundle.addfile(member, io.BytesIO(content))
    data = gzip.compress(archive.getvalue())
    name = f"uv-{architecture}-unknown-linux-musl.tar.gz"
    checksum = f"{hashlib.sha256(data).hexdigest()}  {name}\n".encode()
    requests = []

    async def origin(request):
        assert "Proxy-Authorization" not in request.headers
        requests.append(request.path)
        return web.Response(
            body=checksum if request.path.endswith(".sha256") else data
        )

    monkeypatch.setenv("NO_PROXY", "*")
    async with (
        upstream(origin) as url,
        socks_server(auth=("host-user", "host-secret")) as (socks, calls),
        network_proxy.build_environment(socks) as env,
    ):
        port = destination(url)[1]
        download = httpx.stream

        def redirected(method, url, **kwargs):
            return download(
                method,
                url.replace(
                    "https://github.com",
                    f"http://uv.only-at-proxy.invalid:{port}",
                ),
                **kwargs,
            )

        monkeypatch.setattr(harbor.httpx, "stream", redirected)
        binary = tmp_path / "downloaded-uv"
        await asyncio.to_thread(
            UrsaHarborAgent._stage_uv_binary,
            machine,
            binary,
            env,
        )
        assert binary.read_bytes() == content
        assert binary.stat().st_mode & 0o777 == 0o755

        # Run a real child process to verify uv build inherits the proxy. This
        # fake build backend requests its dependency before emitting a wheel.
        uv = tmp_path / "uv"
        uv.write_text(
            f"#!{sys.executable}\n"
            "import sys, pathlib, urllib.request\n"
            f"urllib.request.urlopen('http://wheel.only-at-proxy.invalid:{port}/dependency').read()\n"
            "pathlib.Path(sys.argv[sys.argv.index('--out-dir') + 1], 'ursa_ai-1.0-py3-none-any.whl').write_bytes(b'wheel')\n"
        )
        uv.chmod(0o700)
        monkeypatch.setattr(harbor.shutil, "which", lambda _name: str(uv))
        wheel = await asyncio.to_thread(
            UrsaHarborAgent._build_wheel, tmp_path, tmp_path / "dist", env
        )
        assert wheel.read_bytes() == b"wheel"
    assert len(requests) == 3
    assert {call[0] for call in calls if call} == {
        "uv.only-at-proxy.invalid",
        "wheel.only-at-proxy.invalid",
    }


@pytest.mark.parametrize("method", ["GET", "CONNECT"])
@pytest.mark.parametrize("failure", ["policy", "auth", "refused"])
async def test_socks_failures_never_fall_back_to_direct_access(
    tmp_path, method, failure
):
    contacted = []

    async def forbidden(request):
        contacted.append(request.path)
        return web.Response(text="direct access must not happen")

    async with (
        upstream(forbidden) as origin,
        socks_server(
            auth=("user", "password"), reject=failure == "refused"
        ) as (socks, calls),
    ):
        if failure == "auth":
            socks = socks.replace("password", "wrong-password")
        allowed = [] if failure == "policy" else ["127.0.0.1"]
        async with proxy(
            tmp_path, allowed_hosts=allowed, upstream_proxy=socks
        ) as url:
            reader, writer = await asyncio.open_connection(*destination(url))
            target = (
                origin if method == "GET" else origin.removeprefix("http://")
            )
            writer.write(
                f"{method} {target} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode()
            )
            await writer.drain()
            response = await asyncio.wait_for(reader.read(), 3)
            assert (
                b"403" if failure == "policy" else b"502"
            ) in response.split(b"\r\n", 1)[0]
            assert b"password" not in response and b"user" not in response
            writer.close()
            await writer.wait_closed()
        assert contacted == []
        if failure == "policy":
            assert not any(
                calls
            )  # Only the listener readiness probe is allowed.


@pytest.mark.parametrize("host", ["only-at-proxy.invalid", "127.0.0.1", "::1"])
async def test_socks_connect_handles_fragmented_replies_and_half_close(host):
    async def echo(reader, writer):
        writer.write((await reader.read()).upper())
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(echo, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with (
        server,
        socks_server(auth=("user", "password"), fragment=True) as (url, calls),
    ):
        reader, writer = await asyncio.wait_for(
            SocksProxy(url).connect(host, port), 2
        )
        writer.write(b"hello")
        await writer.drain()
        writer.write_eof()
        assert await asyncio.wait_for(reader.read(), 2) == b"HELLO"
        writer.close()
        await writer.wait_closed()
        assert calls[-1] == (host, port)


@pytest.mark.parametrize(
    "url",
    [
        "http://user:private@localhost:1080",
        "socks4://localhost:1080",
        "socks5h://localhost",
        "socks5h://user:private@localhost:99999",
        "socks5h://localhost:1080/path",
        "socks5h://user@localhost:1080",
        "socks5h://us%C3%A9r:private@localhost:1080",
        "socks5h://user:privat%C3%A9@localhost:1080",
        "socks5h://usér:private@localhost:1080",
        "socks5h://user:privaté@localhost:1080",
    ],
)
def test_invalid_socks_configuration_does_not_disclose_credentials(url):
    with pytest.raises(ValueError) as error:
        SocksProxy(url)
    assert "private" not in str(error.value)
    assert url not in str(error.value)
    assert type(error.value) is ValueError


@pytest.mark.parametrize("method", ["GET", "CONNECT"])
@pytest.mark.parametrize("stage", ["greeting", "authentication", "connect"])
async def test_socks_handshake_deadline_returns_502_and_closes_connection(
    tmp_path, monkeypatch, method, stage
):
    monkeypatch.setattr(network_proxy, "CONNECT_TIMEOUT", 0.15)
    disconnected = asyncio.Event()
    async with (
        socks_server(
            auth=("user", "password"), stall=stage, disconnected=disconnected
        ) as (socks, calls),
        proxy(tmp_path, allowed_hosts=None, upstream_proxy=socks) as url,
    ):
        reader, writer = await asyncio.open_connection(*destination(url))
        target = (
            "http://only-at-proxy.invalid/"
            if method == "GET"
            else "only-at-proxy.invalid:443"
        )
        writer.write(
            f"{method} {target} HTTP/1.1\r\nHost: only-at-proxy.invalid\r\n\r\n".encode()
        )
        await writer.drain()
        try:
            response = await asyncio.wait_for(reader.read(), 2)
            assert response.startswith(b"HTTP/1.1 502 ")
            assert b"password" not in response
            assert calls, "request never reached the SOCKS server"
            await asyncio.wait_for(disconnected.wait(), 1)
        finally:
            writer.close()
            await writer.wait_closed()


@pytest.mark.parametrize("method", ["GET", "CONNECT"])
async def test_socks_handshake_deadline_does_not_limit_response_stream(
    tmp_path, monkeypatch, method
):
    monkeypatch.setattr(network_proxy, "CONNECT_TIMEOUT", 0.15)

    async def streaming(request):
        # Both the initial response and the body may outlive negotiation.
        await asyncio.sleep(0.25)
        response = web.StreamResponse()
        await response.prepare(request)
        await response.write(b"first")
        await asyncio.sleep(0.25)
        await response.write(b"last")
        return response

    async with (
        upstream(streaming) as origin,
        socks_server(auth=("user", "password"), fragment=True) as (
            socks,
            calls,
        ),
        proxy(tmp_path, allowed_hosts=None, upstream_proxy=socks) as url,
    ):
        reader, writer = await asyncio.open_connection(*destination(url))
        host, port = destination(origin)
        try:
            if method == "CONNECT":
                writer.write(
                    f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}\r\n\r\n".encode()
                )
                await writer.drain()
                assert b"200" in await asyncio.wait_for(
                    reader.readuntil(b"\r\n\r\n"), 2
                )
            target = origin if method == "GET" else "/"
            writer.write(
                f"GET {target} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n".encode()
            )
            await writer.drain()
            response = await asyncio.wait_for(reader.read(), 3)
            assert response.startswith(b"HTTP/1.1 200 ")
            assert b"first" in response and b"last" in response
            assert calls[-1] == (host, port)
        finally:
            writer.close()
            await writer.wait_closed()


@pytest.mark.parametrize("method", ["GET", "CONNECT"])
async def test_socks_reset_during_negotiation_returns_502(
    tmp_path, method, caplog
):
    reset = asyncio.Event()

    async def reset_connection(reader, writer):
        if not await reader.read(2):
            await network_proxy.close(writer)
            return
        writer.get_extra_info("socket").setsockopt(
            socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
        )
        writer.transport.abort()
        reset.set()

    server = await asyncio.start_server(reset_connection, "127.0.0.1", 0)
    socks = f"socks5h://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    async with (
        server,
        proxy(tmp_path, allowed_hosts=None, upstream_proxy=socks) as url,
    ):
        reader, writer = await asyncio.open_connection(*destination(url))
        target = (
            "http://only-at-proxy.invalid/"
            if method == "GET"
            else "only-at-proxy.invalid:443"
        )
        writer.write(
            f"{method} {target} HTTP/1.1\r\nHost: only-at-proxy.invalid\r\n\r\n".encode()
        )
        await writer.drain()
        try:
            response = await asyncio.wait_for(reader.read(), 2)
            assert reset.is_set()
            assert response.startswith(b"HTTP/1.1 502 ")
            assert "Unhandled exception" not in caplog.text
        finally:
            writer.close()
            await writer.wait_closed()


async def test_runtime_launches_and_retires_local_model_forward(
    tmp_path, monkeypatch
):
    from harbor.models.task.config import NetworkMode

    from tests.integrations.harbor.helpers import _environment

    async def echo(request):
        return web.Response(text=request.path_qs)

    env = _environment(
        tmp_path,
        network_mode=NetworkMode.ALLOWLIST,
        allowed_hosts=("127.0.0.1",),
        upstream_proxy="",
    )
    # Substitute the bind path in the runtime's command. The bridge itself
    # runs in a child process and announces its own dynamically assigned port.
    runtime = Path(env._runtime_path)
    runtime.write_text(r"""#!/bin/bash
set -eu
command="${@: -1}"
exec sh -c "${command//\/run\/ursa-proxy/$PROXY_MOUNT}"
""")
    runtime.chmod(0o755)
    async with upstream(echo) as origin:
        try:
            await env._prepare_network_proxy(env.network_policy)
            monkeypatch.setenv("PROXY_MOUNT", env._proxy_temp.name)
            await env._start_proxy_bridge()
            model = await env._forward_model_url(origin + "/v1/models?limit=1")
            assert destination(model) != destination(origin)
            async with httpx.AsyncClient(trust_env=False) as client:
                response = await client.get(model)
                assert response.text == "/v1/models?limit=1"
        finally:
            await env.stop(delete=True)
        with pytest.raises(OSError):
            await asyncio.open_connection(*destination(model))


async def test_replacing_a_socket_during_shutdown_preserves_new_listener(
    tmp_path,
):
    path = tmp_path / "host.sock"
    async with AsyncExitStack() as stack:
        async with host_server(path, None):
            path.unlink()
            await stack.enter_async_context(host_server(path, None))
        assert path.is_socket()
    assert not path.exists()


async def test_bridge_announces_port_and_disconnects_when_host_is_gone(
    tmp_path, capsys
):
    import json
    import signal
    from argparse import Namespace

    path = tmp_path / "proxy.sock"
    args = Namespace(socket=path, port=0, host="127.0.0.1", target=None)
    original = signal.getsignal(signal.SIGTERM)
    bridge = asyncio.create_task(network_proxy.run(args))
    try:
        async with asyncio.timeout(10):
            while not (announcement := capsys.readouterr().out):
                if bridge.done():
                    await bridge
                await asyncio.sleep(0.01)
            port = json.loads(announcement)["port"]
            reader, writer = await asyncio.open_connection(args.host, port)
            try:
                assert await reader.read() == b""
            finally:
                await network_proxy.close(writer)
    finally:
        bridge.cancel()
        await asyncio.gather(bridge, return_exceptions=True)
        asyncio.get_running_loop().remove_signal_handler(signal.SIGTERM)
        signal.signal(signal.SIGTERM, original)
    with pytest.raises(OSError):
        await asyncio.open_connection(args.host, port)


def test_bridge_cli_reports_port_collision(tmp_path, monkeypatch, capsys):
    import signal

    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "bridge",
                "--socket",
                str(tmp_path / "host.sock"),
                "--port",
                str(occupied.getsockname()[1]),
            ],
        )
        original = signal.getsignal(signal.SIGTERM)
        try:
            with pytest.raises(OSError):
                network_proxy.main()
        finally:
            signal.signal(signal.SIGTERM, original)
    assert not capsys.readouterr().out


async def test_proxy_refuses_credentials_in_request_target(tmp_path):
    async with proxy(tmp_path) as url:
        reader, writer = await asyncio.open_connection(*destination(url))
        try:
            writer.write(
                b"GET http://user:secret@127.0.0.1/ HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
            )
            await writer.drain()
            response = await asyncio.wait_for(reader.read(), 5)
            assert response.startswith(b"HTTP/1.1 400 ")
            assert b"secret" not in response
        finally:
            await network_proxy.close(writer)


@pytest.mark.parametrize(
    "problem,diagnostic",
    [
        ("wrong platform", "checksum file"),
        ("corrupt", "SHA-256"),
        ("missing binary", "does not contain uv"),
    ],
)
def test_untrusted_uv_release_is_never_published(
    tmp_path, monkeypatch, problem, diagnostic
):
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as bundle:
        bundle.addfile(tarfile.TarInfo("bundle/README"))
        if problem != "missing binary":
            bundle.addfile(tarfile.TarInfo("bundle/uv"))
    payload = archive.getvalue()
    digest = hashlib.sha256(payload).hexdigest()

    @contextmanager
    def serve_release(method, url, **kwargs):
        if url.endswith(".sha256"):
            filename = url.rsplit("/", 1)[1].removesuffix(".sha256")
            if problem == "wrong platform":
                filename = "uv-other-platform.tar.gz"
            data = f"{digest}  {filename}\n".encode()
        else:
            data = payload[:-1] if problem == "corrupt" else payload
        yield httpx.Response(
            200, request=httpx.Request(method, url), content=data
        )

    monkeypatch.setattr(httpx, "stream", serve_release)
    target = tmp_path / "uv"
    with pytest.raises(RuntimeError, match=diagnostic):
        UrsaHarborAgent._stage_uv_binary("amd64", target)
    assert not target.exists()


def test_unsupported_image_architecture_fails_before_install(tmp_path):
    with pytest.raises(RuntimeError, match="s390x"):
        UrsaHarborAgent._stage_uv_binary("s390x", tmp_path / "uv")


async def test_revoked_proxy_closes_new_connections_before_forwarding():
    # The server can still accept a client between revocation and closing
    # the listening socket.
    async with httpx.AsyncHTTPTransport() as transport:
        policy = HostProxy(transport, allowed_hosts=None)
        async with await asyncio.start_server(
            policy.handle, "127.0.0.1", 0
        ) as server:
            await policy.stop()
            reader, writer = await asyncio.open_connection(
                *server.sockets[0].getsockname()
            )
            try:
                assert await asyncio.wait_for(reader.read(), 5) == b""
            finally:
                await network_proxy.close(writer)


@pytest.mark.parametrize(
    "request_bytes",
    [
        b"broken request\r\n\r\n",
        b"POST {url}/ HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4\r\n\r\na",
    ],
)
async def test_malformed_or_truncated_requests_fail_closed(
    tmp_path, request_bytes
):
    complete = []

    async def receive(request):
        complete.append(await request.read())
        return web.Response()

    async with upstream(receive) as origin, proxy(tmp_path) as url:
        reader, writer = await asyncio.open_connection(*destination(url))
        try:
            writer.write(request_bytes.replace(b"{url}", origin.encode()))
            writer.write_eof()
            reply = await asyncio.wait_for(reader.read(), 5)
            assert reply.startswith(b"HTTP/1.1 400 ")
            assert not complete
        finally:
            await network_proxy.close(writer)


async def test_relay_delivers_response_when_tls_peer_cannot_half_close(
    tmp_path,
):
    import ssl

    from tests.integrations.harbor.socket_proxy_smoke import local_tls_context

    tls = local_tls_context(tmp_path)
    client_tls = ssl.create_default_context(cafile=str(tmp_path / "cert.pem"))

    async def echo(reader, writer):
        try:
            writer.write(await reader.readline())
            await writer.drain()
        finally:
            await network_proxy.close(writer)

    async with (
        asyncio.timeout(10),
        await asyncio.start_server(echo, "127.0.0.1", 0, ssl=tls) as origin,
    ):
        peer = await asyncio.open_connection(
            *origin.sockets[0].getsockname(), ssl=client_tls
        )
        relayed = asyncio.get_running_loop().create_future()

        async def forward(reader, writer):
            try:
                await network_proxy.relay(reader, writer, *peer)
                relayed.set_result(None)
            except Exception as exc:
                relayed.set_exception(exc)
            finally:
                await network_proxy.close(writer)

        async with await asyncio.start_server(
            forward, "127.0.0.1", 0
        ) as bridge:
            reader, writer = await asyncio.open_connection(
                *bridge.sockets[0].getsockname()
            )
            try:
                writer.write(b"request\n")
                writer.write_eof()
                assert await reader.read() == b"request\n"
                await relayed
            finally:
                await network_proxy.close(writer)
