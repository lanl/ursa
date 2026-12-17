"""Allowlisted HTTP(S) over a Unix socket for isolated Harbor environments.

The environment owns the host server and starts this file's stdlib-only bridge
inside its network namespace. Keep third-party imports out of the bridge path.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import hmac
import ipaddress
import json
import logging
import os
import secrets
import signal
import ssl
import sys
from functools import partial
from pathlib import Path
from urllib.parse import unquote, urlsplit

CONNECT_TIMEOUT = 10
logger = logging.getLogger(__name__)


def authority(value: str) -> tuple[str, int]:
    """Parse a destination authority, including bracketed IPv6 addresses."""
    parsed = urlsplit(f"//{value}")
    if (
        not parsed.hostname
        or parsed.port is None
        or not 1 <= parsed.port <= 65535
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "Expected an exact HOST:PORT (no URL, path, or wildcard)"
        )
    host = parsed.hostname.rstrip(".").lower()
    if not host:
        raise ValueError("Invalid hostname")
    try:
        host = str(ipaddress.ip_address(host))
    except ValueError:
        host = host.encode("idna").decode("ascii")
        if any(c not in "abcdefghijklmnopqrstuvwxyz0123456789.-" for c in host):
            raise ValueError("Invalid hostname") from None
    return host, parsed.port


def destination(url: str) -> tuple[str, int]:
    parsed = urlsplit(url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
    ):
        raise ValueError(
            "Expected an HTTP(S) URL without credentials or fragment"
        )
    host = parsed.hostname
    if ":" in host:
        host = f"[{host}]"
    port = parsed.port
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    return authority(f"{host}:{port}")


def end_to_end_headers(headers):
    # Strip both standard hop-by-hop headers and Connection-nominated fields.
    excluded = {
        b"connection",
        b"keep-alive",
        b"proxy-authenticate",
        b"proxy-authorization",
        b"proxy-connection",
        b"te",
        b"trailer",
        b"transfer-encoding",
        b"upgrade",
        b"host",
    }
    for name, value in headers:
        if name.lower() == b"connection":
            excluded.update(part.strip().lower() for part in value.split(b","))
    return [(k, v) for k, v in headers if k.lower() not in excluded]


async def close(writer):
    writer.close()
    try:
        await asyncio.wait_for(writer.wait_closed(), 1)
    except (OSError, asyncio.TimeoutError):
        writer.transport.abort()
    except asyncio.CancelledError:
        writer.transport.abort()
        raise


async def relay(reader, writer, peer_reader, peer_writer):
    """Bounded-buffer, bidirectional forwarding, including TCP half-closes."""

    async def copy(source, target):
        while data := await source.read(65536):
            target.write(data)
            await target.drain()
        if target.can_write_eof():
            target.write_eof()
            await target.drain()

    tasks = [
        asyncio.create_task(copy(reader, peer_writer)),
        asyncio.create_task(copy(peer_reader, writer)),
    ]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await close(peer_writer)


class SocksProxy:
    """Host-side SOCKS5 CONNECT, with destination DNS handled by the proxy."""

    def __init__(self, url: str):
        try:
            parsed = urlsplit(url)
            if (
                parsed.scheme not in {"socks5", "socks5h"}
                or not parsed.hostname
                or parsed.path not in {"", "/"}
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError
            host = parsed.hostname
            authority(
                f"[{host}]:{parsed.port}"
                if ":" in host
                else f"{host}:{parsed.port}"
            )
            if parsed.username is not None or parsed.password is not None:
                username = unquote(parsed.username or "").encode("ascii")
                password = unquote(parsed.password or "").encode("ascii")
                if not (
                    1 <= len(username) <= 255 and 1 <= len(password) <= 255
                ):
                    raise ValueError
        except ValueError:
            # A URL can contain credentials; never include it in diagnostics.
            raise ValueError(
                "Expected a socks5:// or socks5h:// proxy URL with an explicit port and optional ASCII username:password"
            ) from None
        # python-socks uses rdns=True instead of a separate socks5h scheme.
        self.url = parsed._replace(scheme="socks5").geturl()

    async def wait_until_ready(self):
        """Wait for the tunnel's listener before exposing its HTTP proxy."""
        setting = "URSA_HARBOR_PROXY_WAIT_TIMEOUT"
        try:
            timeout = float(os.environ.get(setting, "120"))
            if not 0 < timeout < float("inf"):
                raise ValueError
        except ValueError:
            raise ValueError(
                f"{setting} must be a positive number of seconds"
            ) from None
        parsed = urlsplit(self.url)
        endpoint = f"{parsed.hostname}:{parsed.port}"
        waiting = False
        try:
            async with asyncio.timeout(timeout):
                while True:
                    try:
                        _, writer = await asyncio.wait_for(
                            asyncio.open_connection(
                                parsed.hostname, parsed.port
                            ),
                            CONNECT_TIMEOUT,
                        )
                    except OSError:
                        if not waiting:
                            logger.warning(
                                "Waiting up to %gs for upstream SOCKS proxy at %s",
                                timeout,
                                endpoint,
                            )
                            waiting = True
                        await asyncio.sleep(1)
                    else:
                        await close(writer)
                        return
        except TimeoutError:
            raise TimeoutError(
                f"Upstream SOCKS proxy at {endpoint} was not ready after {timeout:g}s; "
                "start holepunch or increase URSA_HARBOR_PROXY_WAIT_TIMEOUT"
            ) from None

    async def connect(self, host: str, port: int):
        from python_socks.async_.asyncio.v2 import Proxy

        stream = await Proxy.from_url(self.url, rdns=True).connect(
            host, port, timeout=CONNECT_TIMEOUT
        )
        return stream.reader, stream.writer


class _Connections:
    """Revoke active streams and close late arrivals during proxy shutdown."""

    def __init__(self):
        self.tasks = set()
        self.closing = False

    async def stop(self):
        self.closing = True
        tasks = tuple(self.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def serve(self, handler, reader, writer):
        if self.closing:
            await close(writer)
            return
        task = asyncio.current_task()
        self.tasks.add(task)
        try:
            await handler(reader, writer)
        finally:
            try:
                await close(writer)
            finally:
                self.tasks.discard(task)


class HostProxy:
    """Forward HTTP(S); allowed_hosts=None explicitly permits any destination."""

    def __init__(
        self,
        transport,
        allowed_hosts,
        socks_proxy=None,
        authorization=None,
        local_targets=(),
    ):
        self.transport = transport
        self.allowed_hosts = allowed_hosts
        self.authorization = authorization
        self.local_targets = local_targets
        self.connect = (
            socks_proxy.connect if socks_proxy else asyncio.open_connection
        )
        self._connections = _Connections()

    def permits(self, endpoint):
        host, _port = endpoint
        return self.allowed_hosts is None or any(
            host == entry
            or (entry.startswith("*.") and host.endswith(entry[1:]))
            for entry in self.allowed_hosts
        )

    async def stop(self):
        await self._connections.stop()

    async def handle(self, reader, writer):
        await self._connections.serve(self._forward, reader, writer)

    async def _forward(self, reader, writer):
        import anyio
        import h11
        import httpx
        from python_socks import ProxyError

        protocol = h11.Connection(h11.SERVER, max_incomplete_event_size=65536)
        response_started = False
        method = None

        async def event():
            while True:
                result = protocol.next_event()
                if result is not h11.NEED_DATA:
                    return result
                data = await asyncio.wait_for(reader.read(65536), timeout=300)
                protocol.receive_data(data)

        async def send(value):
            writer.write(protocol.send(value))
            await writer.drain()

        async def reject(status, body=b"", headers=()):
            nonlocal response_started
            response_started = True
            headers = [
                (b"Connection", b"close"),
                (b"Content-Length", str(len(body)).encode()),
                *headers,
            ]
            # Malformed requests may leave h11 unable to serialize a response.
            writer.write(
                f"HTTP/1.1 {status} Proxy Error\r\n".encode()
                + b"".join(k + b": " + v + b"\r\n" for k, v in headers)
                + b"\r\n"
            )
            if method != "HEAD":
                writer.write(body)
            await writer.drain()

        try:
            # Read exactly the headers: CONNECT payload must stay in reader.
            headers = await asyncio.wait_for(
                reader.readuntil(b"\r\n\r\n"), timeout=15
            )
            protocol.receive_data(headers)
            # A fresh h11 server emits Request first or raises ProtocolError.
            request = await event()
            method = request.method.decode("ascii")
            if self.authorization is not None and not hmac.compare_digest(
                dict(request.headers).get(b"proxy-authorization", b""),
                self.authorization,
            ):
                await reject(
                    407,
                    headers=[
                        (b"Proxy-Authenticate", b'Basic realm="ursa-build"')
                    ],
                )
                return
            target = request.target.decode("ascii")
            if method == "CONNECT":
                endpoint = authority(target)
            else:
                endpoint = destination(target)
            if not self.permits(endpoint):
                await reject(403, b"Destination is not allowlisted\n")
                return
            if method == "CONNECT":
                # Registered model forwards terminate on this host.
                connect = (
                    asyncio.open_connection
                    if endpoint in self.local_targets
                    else self.connect
                )
                peer_reader, peer_writer = await asyncio.wait_for(
                    connect(*endpoint), timeout=CONNECT_TIMEOUT
                )
                try:
                    writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                    await writer.drain()
                    response_started = True
                    await relay(reader, writer, peer_reader, peer_writer)
                finally:
                    await close(peer_writer)
                return

            async def body():
                while True:
                    item = await event()
                    if isinstance(item, h11.EndOfMessage):
                        return
                    # Until EndOfMessage, h11 emits Data and reports truncated
                    # or malformed bodies as RemoteProtocolError.
                    yield item.data

            if any(
                k.lower() == b"expect" and v.lower() == b"100-continue"
                for k, v in request.headers
            ):
                await send(
                    h11.InformationalResponse(status_code=100, headers=[])
                )
            # Use the transport directly: client-level cookies and default
            # headers must never become part of a forwarded request.
            outbound = httpx.Request(
                method,
                target,
                headers=end_to_end_headers(request.headers),
                content=body(),
                extensions={
                    "timeout": {
                        "connect": CONNECT_TIMEOUT,
                        "read": 300,
                        "write": 300,
                        "pool": 300,
                    }
                },
            )
            response = await self.transport.handle_async_request(outbound)
            try:
                response_headers = end_to_end_headers(response.headers.raw)
                response_headers.append((b"connection", b"close"))
                await send(
                    h11.Response(
                        status_code=response.status_code,
                        headers=response_headers,
                    )
                )
                response_started = True
                async for chunk in response.aiter_raw():
                    await send(h11.Data(data=chunk))
                await send(h11.EndOfMessage())
            finally:
                await response.aclose()
        except (
            ValueError,
            OSError,
            TimeoutError,
            asyncio.IncompleteReadError,
            asyncio.LimitOverrunError,
            anyio.BrokenResourceError,
            anyio.ClosedResourceError,
            h11.ProtocolError,
            httpx.HTTPError,
            httpx.InvalidURL,
            ProxyError,
        ) as exc:
            if not response_started:
                # Do not expose upstream URLs, credentials, or response bodies.
                status = (
                    400
                    if isinstance(
                        exc, (ValueError, h11.ProtocolError, httpx.InvalidURL)
                    )
                    else 502
                )
                with contextlib.suppress(OSError):
                    await reject(status)


@contextlib.asynccontextmanager
async def _serve_proxy(
    listen,
    allowed_hosts,
    upstream_proxy,
    *,
    authorization=None,
    local_targets=(),
):
    import httpx

    socks_proxy = SocksProxy(upstream_proxy) if upstream_proxy else None
    options = {"verify": ssl.create_default_context(), "trust_env": False}
    if socks_proxy:
        from httpx_socks import AsyncProxyTransport

        await socks_proxy.wait_until_ready()
        transport = AsyncProxyTransport.from_url(
            socks_proxy.url, rdns=True, **options
        )
    else:
        transport = httpx.AsyncHTTPTransport(**options)
    async with transport:
        proxy = HostProxy(
            transport,
            allowed_hosts,
            socks_proxy,
            authorization=authorization,
            local_targets=local_targets,
        )
        server = await listen(proxy.handle)
        try:
            yield server
        finally:
            # Python 3.13 waits for accepted connections in wait_closed();
            # revoke them before waiting for the listening server to finish.
            server.close()
            await proxy.stop()
            await server.wait_closed()


@contextlib.asynccontextmanager
async def host_server(
    socket_path: Path, allowed_hosts, *, upstream_proxy=None, local_targets=()
):
    socket_path = socket_path.absolute()
    socket_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    parent = socket_path.parent.stat()
    if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        raise ValueError("Socket directory must be owned by you and mode 0700")
    if socket_path.exists() or socket_path.is_symlink():
        raise FileExistsError(socket_path)
    listen = partial(asyncio.start_unix_server, path=socket_path, limit=65536)
    async with _serve_proxy(
        listen, allowed_hosts, upstream_proxy, local_targets=local_targets
    ) as server:
        os.chmod(socket_path, 0o600)
        inode = socket_path.stat().st_ino
        try:
            yield server
        finally:
            if socket_path.exists() and socket_path.stat().st_ino == inode:
                socket_path.unlink()


@contextlib.asynccontextmanager
async def build_environment(upstream_proxy):
    """Provide an authenticated loopback HTTP proxy to host build tools.

    Return a private subprocess environment, never change os.environ. Build
    tools see only a temporary credential; SOCKS credentials stay in this process.
    """
    if not upstream_proxy:
        yield None
        return
    token = secrets.token_urlsafe(32)
    authorization = b"Basic " + base64.b64encode(f"ursa:{token}".encode())
    listen = partial(
        asyncio.start_server, host="127.0.0.1", port=0, limit=65536
    )
    async with _serve_proxy(
        listen, None, upstream_proxy, authorization=authorization
    ) as server:
        port = server.sockets[0].getsockname()[1]
        endpoint = f"http://ursa:{token}@127.0.0.1:{port}"
        environment = dict(os.environ)
        environment.pop("URSA_HARBOR_UPSTREAM_PROXY", None)
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
            environment[name] = environment[name.lower()] = (
                "localhost,127.0.0.1,::1" if name == "NO_PROXY" else endpoint
            )
        yield environment


@contextlib.asynccontextmanager
async def bridge_server(
    socket_path: Path, port=0, *, host="127.0.0.1", target=None
):
    connections = _Connections()

    async def handle(reader, writer):
        try:
            peer_reader, peer_writer = await asyncio.open_unix_connection(
                socket_path
            )
            try:
                if target is not None:
                    # Dedicated model forwards preserve TLS end to end and
                    # avoid sending unrelated container loopback traffic out.
                    peer_writer.write(
                        f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode()
                    )
                    await peer_writer.drain()
                    headers = await asyncio.wait_for(
                        peer_reader.readuntil(b"\r\n\r\n"), 15
                    )
                    if (
                        headers.split(b"\r\n", 1)[0]
                        != b"HTTP/1.1 200 Connection Established"
                    ):
                        return
                await relay(reader, writer, peer_reader, peer_writer)
            finally:
                await close(peer_writer)
        except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError):
            pass

    server = await asyncio.start_server(
        partial(connections.serve, handle), host, port
    )
    try:
        yield server
    finally:
        server.close()
        await connections.stop()
        await server.wait_closed()


async def run(args):
    asyncio.get_running_loop().add_signal_handler(
        signal.SIGTERM, asyncio.current_task().cancel
    )
    async with bridge_server(
        args.socket, args.port, host=args.host, target=args.target
    ) as server:
        port = server.sockets[0].getsockname()[1]
        sys.stdout.write(json.dumps({"port": port}) + "\n")
        sys.stdout.flush()
        await server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--target")
    args = parser.parse_args()
    with contextlib.suppress(KeyboardInterrupt, asyncio.CancelledError):
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
