#!/usr/bin/env python3
"""Strict single-host HTTP CONNECT allowlist proxy for offline Codex evaluation.

Allows ONLY HTTPS CONNECT tunnels to ALLOWED_HOSTS (default: api.tokenwave.us:443),
forwarding through UPSTREAM_PROXY if configured, and hard-rejecting ALL other hosts/ports
with HTTP 403 Forbidden. Designed to run as a sidecar attached to both an external bridge
and a Docker `--internal` network so the agent container has ZERO kernel-level internet route.
"""

import os
import select
import socket
import threading
from urllib.parse import urlparse

LISTEN_HOST = os.environ.get("LISTEN_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("LISTEN_PORT", "18080"))
ALLOWED_HOSTS = {
    h.strip().lower()
    for h in os.environ.get("ALLOWED_HOSTS", "api.tokenwave.us:443").split(",")
    if h.strip()
}
UPSTREAM_PROXY = os.environ.get("UPSTREAM_PROXY", "").strip()


def relay(a: socket.socket, b: socket.socket) -> None:
    try:
        while True:
            r, _, _ = select.select([a, b], [], [], 300)
            if not r:
                break
            for s in r:
                data = s.recv(65536)
                if not data:
                    return
                (b if s is a else a).sendall(data)
    except OSError:
        pass


def open_upstream(target: str) -> socket.socket:
    host, port_s = target.rsplit(":", 1)
    port = int(port_s)
    if UPSTREAM_PROXY:
        pu = urlparse(UPSTREAM_PROXY)
        up = socket.create_connection((pu.hostname, pu.port or 8080), timeout=30)
        up.sendall(f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n".encode())
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = up.recv(4096)
            if not chunk:
                up.close()
                raise RuntimeError("Upstream proxy closed during CONNECT")
            resp += chunk
        status_line = resp.split(b"\r\n", 1)[0].decode(errors="replace")
        if " 200 " not in status_line:
            up.close()
            raise RuntimeError(f"Upstream proxy rejected CONNECT: {status_line}")
        return up
    return socket.create_connection((host, port), timeout=30)


def handle_client(conn: socket.socket, addr) -> None:
    try:
        req = b""
        conn.settimeout(30)
        while b"\r\n\r\n" not in req and len(req) < 16384:
            chunk = conn.recv(4096)
            if not chunk:
                return
            req += chunk
        first_line = req.split(b"\r\n", 1)[0].decode(errors="replace").strip()
        parts = first_line.split()
        if len(parts) < 2:
            conn.sendall(b"HTTP/1.1 400 Bad Request\r\n\r\n")
            return
        method, target = parts[0].upper(), parts[1].lower()
        if method != "CONNECT":
            print(f"[BLOCK] {addr[0]} {first_line}", flush=True)
            conn.sendall(
                b"HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\n"
                b"Blocked by offline evaluation firewall (only LLM API CONNECT allowed).\n"
            )
            return
        if ":" not in target:
            target = f"{target}:443"
        if target not in ALLOWED_HOSTS:
            print(f"[BLOCK] {addr[0]} CONNECT {target}", flush=True)
            conn.sendall(
                b"HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\n"
                b"Blocked by offline evaluation firewall: host not in allowlist.\n"
            )
            return
        print(f"[ALLOW] {addr[0]} CONNECT {target}", flush=True)
        up = open_upstream(target)
        try:
            conn.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            conn.settimeout(None)
            up.settimeout(None)
            relay(conn, up)
        finally:
            up.close()
    except Exception as e:
        print(f"[ERR]   {addr[0]} {e}", flush=True)
        try:
            conn.sendall(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
        except OSError:
            pass
    finally:
        conn.close()


def main() -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((LISTEN_HOST, LISTEN_PORT))
    srv.listen(128)
    print(f"[allowlist-proxy] Listening on {LISTEN_HOST}:{LISTEN_PORT} allow={sorted(ALLOWED_HOSTS)}", flush=True)
    while True:
        conn, addr = srv.accept()
        threading.Thread(target=handle_client, args=(conn, addr), daemon=True).start()


if __name__ == "__main__":
    main()
