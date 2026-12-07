"""Small home-network HTTP service; no request handler touches hardware."""
from __future__ import annotations

import io
import json
import logging
import secrets
import socket
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from types import TracebackType
from typing import Any
from urllib.parse import parse_qs, urlsplit
from zoneinfo import available_timezones

from PIL import Image

from arcade_clock import __version__
from arcade_clock.config import ConfigError
from arcade_clock.control import ControlStore
from arcade_clock.faces import FACES
from arcade_clock.landscape.models import Location
from arcade_clock.landscape.themes import THEME_OPTIONS

_STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
           "/style.css": ("style.css", "text/css; charset=utf-8"),
           "/app.js": ("app.js", "text/javascript; charset=utf-8"),
           "/pixel.woff2": ("pixel.woff2", "font/woff2")}
_LIMIT = 16384


def _lookup_locations(query: str) -> tuple[Location, ...]:
    from arcade_clock.landscape.service import resolve_locations

    return resolve_locations(query)


class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], owner: ControlServer) -> None:
        self.owner = owner
        self._slots = threading.BoundedSemaphore(8)
        super().__init__(address, _Handler)

    def process_request(self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any) -> None:
        assert isinstance(request, socket.socket)  # HTTPServer accepts TCP only.
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            request.settimeout(5)
            super().process_request(request, client_address)
        except Exception:
            self._slots.release()
            raise

    def process_request_thread(self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def handle_error(self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any) -> None:
        logging.getLogger("clock.web").exception("web_request_failed")


class ControlServer:
    def __init__(self, store: ControlStore, *, host: str = "0.0.0.0", port: int = 8080) -> None:
        self.store = store
        self.token = secrets.token_urlsafe(32)
        self.hosts = {"localhost", "127.0.0.1", socket.gethostname().lower(), socket.getfqdn().lower()}
        self.hosts.add(socket.gethostname().split(".")[0].lower() + ".local")
        if host != "0.0.0.0":
            self.hosts.add(host.lower())
        for name in (socket.gethostname(), socket.getfqdn()):
            try:
                self.hosts.update(str(info[4][0]).lower() for info in socket.getaddrinfo(name, None, socket.AF_INET))
            except OSError:
                pass
        self._server = _HTTPServer((host, port), self)
        self.port = self._server.server_port
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True, name="clock-web")

    def __enter__(self) -> ControlServer:
        self._thread.start()
        logging.getLogger("clock.web").info("web_started", extra={"port": self.port})
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=6)


class _Handler(BaseHTTPRequestHandler):
    server: _HTTPServer
    server_version = "ArcadeClock"

    def log_message(self, format: str, *args: Any) -> None:
        # Avoid logging untrusted request lines or tokens.
        pass

    def _respond(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, value: object) -> None:
        self._respond(status, json.dumps(value).encode(), "application/json")

    def _trusted(self) -> bool:
        try:
            host = self.headers.get("Host", "")
            parsed = urlsplit("http://" + host)
            hosts = self.server.owner.hosts | {str(self.connection.getsockname()[0])}
            allowed = parsed.hostname in hosts and parsed.port in (None, self.server.owner.port)
        except ValueError:
            allowed = False
        if not allowed:
            self._json(403, {"error": "Use your clock's hostname or local IP address"})
        return allowed

    def do_GET(self) -> None:
        if not self._trusted():
            return
        owner = self.server.owner
        path = urlsplit(self.path).path
        if path == "/api/state":
            self._json(200, {**owner.store.state(), "token": owner.token, "version": __version__,
                             "landscape_themes": [{"id": key, "title": title} for key, title in THEME_OPTIONS.items()],
                             "games": [{"id": key, "title": entry.title, "art": f"/art/{key}.png" if entry.splash else None}
                                       for key, entry in FACES.items()]})
        elif path == '/api/locations':
            query = parse_qs(urlsplit(self.path).query).get('q', [''])[0].strip()
            if not 2 <= len(query) <= 100 or not query.isprintable():
                self._json(400, {'error': 'Enter a city name of 2–100 characters.'})
                return
            try:
                self._json(200, {'locations': [asdict(location) for location in _lookup_locations(query)]})
            except (OSError, ValueError) as exc:
                logging.getLogger('clock.web').warning('location_search_failed', extra={'reason': str(exc)})
                self._json(502, {'error': 'City search is unavailable. Check the internet connection and try again.'})
        elif path == "/api/timezones":
            self._json(200, sorted(available_timezones()))
        elif path == "/api/frame.png":
            frame = owner.store.frame()
            if frame is None:
                self._json(503, {"error": "Waiting for the first display frame"})
                return
            output = io.BytesIO()
            Image.frombytes("RGB", (64, 64), frame).save(output, format="PNG")
            self._respond(200, output.getvalue(), "image/png")
        elif path in _STATIC:
            filename, content_type = _STATIC[path]
            self._respond(200, files("arcade_clock.web").joinpath("static", filename).read_bytes(), content_type)
        else:
            for key, entry in FACES.items():
                if path == f"/art/{key}.png" and entry.splash:
                    self._respond(200, files("arcade_clock.assets.splashes").joinpath(entry.splash).read_bytes(), "image/png")
                    return
            self._json(404, {"error": "Page not found"})

    def do_PUT(self) -> None:
        self._mutate()

    def do_POST(self) -> None:
        self._mutate()

    def _mutate(self) -> None:
        if not self._trusted():
            return
        owner = self.server.owner
        origin = self.headers.get("Origin")
        if ((origin is not None and origin != "http://" + self.headers.get("Host", ""))
            or not secrets.compare_digest(self.headers.get("X-Arcade-Token", ""), owner.token)):
            self._json(403, {"error": "Reconnect to the control panel and try again"})
            return
        if self.headers.get_content_type() != "application/json":
            self._json(415, {"error": "Send settings as application/json"})
            return
        try:
            if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
                raise ValueError("A single Content-Length is required")
            length = int(self.headers["Content-Length"])
            if length < 0:
                raise ValueError("Invalid request length")
            if length > _LIMIT:
                self._json(413, {"error": "Request is too large"})
                return
            data = json.loads(self.rfile.read(length))
            path = urlsplit(self.path).path
            if self.command == "PUT" and path == "/api/settings":
                owner.store.save(data)
                self._json(200, owner.store.state())
            elif self.command == "POST" and path == "/api/start":
                if not isinstance(data, dict) or set(data) != {"game"}:
                    raise ConfigError("Provide the game to start")
                owner.store.start_game(data["game"])
                self._json(202, owner.store.state())
            elif self.command == "POST" and path == "/api/only":
                if not isinstance(data, dict) or set(data) != {"game"}:
                    raise ConfigError("Provide the clock face to use exclusively")
                owner.store.only_use(data["game"])
                self._json(202, owner.store.state())
            elif self.command == "POST" and path == "/api/landscape-test":
                if not isinstance(data, dict) or set(data) != {"active"}:
                    raise ConfigError("Provide whether the landscape test is active")
                owner.store.test_landscape(data["active"])
                self._json(202, owner.store.state())
            else:
                self._json(404, {"error": "Control not found"})
        except (ValueError, ConfigError) as exc:
            self._json(400, {"error": str(exc)})
        except OSError:
            logging.getLogger("clock.web").exception("settings_save_failed")
            self._json(500, {"error": "Could not save settings. Check free disk space and file permissions on the clock."})
