"""Local web server for the studio (stdlib only; binds 127.0.0.1).

GET  /                 the page            GET  /events     server-sent events (state, chat, block, ...)
GET  /static/app.{css,js}  page assets
GET  /bg/<page>.png    page background     GET  /export     download the paper as .ntb
GET  /memory           remembered facts    GET  /trace      recent agent trace events
POST /chat {text}      start a user turn   POST /stop       stop the running turn
POST /confirm {id,ok}  answer a publish confirmation
POST /memory {op,...}  remember {key,value,source?} | forget {key}
POST /upload?name=...  raw file body       POST /page       add a blank page
POST /edit {op, ...}   user edit: erase {block} | move {block,dx,dy} | undo | delete_page {page} | title {title}
"""

from __future__ import annotations

import json
import queue
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from notability_ai.studio.session import Studio, safe_name

STATIC = Path(__file__).parent / "static"
STATIC_TYPES = {"app.css": "text/css; charset=utf-8", "app.js": "application/javascript; charset=utf-8"}
MAX_UPLOAD = 64 * 1024 * 1024


def make_handler(studio: Studio):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json", extra: dict = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode())

        def _body(self) -> bytes:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_UPLOAD:
                raise ValueError("file too large")
            return self.rfile.read(n)

        def do_GET(self) -> None:
            u = urlparse(self.path)
            if u.path == "/":
                return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path.startswith("/static/"):
                name = u.path[len("/static/") :]
                if name not in STATIC_TYPES:
                    return self._send(404, b"")
                return self._send(200, (STATIC / name).read_bytes(), STATIC_TYPES[name])
            if u.path == "/events":
                return self._events()
            if u.path.startswith("/bg/"):
                try:
                    png = studio.doc.background_png(int(u.path[4:].split(".")[0]))
                except (ValueError, IndexError):
                    png = None
                return self._send(200, png.read_bytes(), "image/png") if png else self._send(404, b"")
            if u.path == "/memory":
                return self._json(200, {"entries": studio.memory.items()})
            if u.path == "/trace":
                return self._json(200, {"events": studio.trace_events()})
            if u.path == "/replay":
                return self._json(200, {"events": studio.replay_events()})
            if u.path == "/export":
                out = studio.doc.export_ntb(studio.dir / "export" / f"{safe_name(studio.doc.title)}.ntb")
                return self._send(
                    200, Path(out["ntb"]).read_bytes(), "application/octet-stream", {"Content-Disposition": f'attachment; filename="{Path(out["ntb"]).name}"'}
                )
            self._send(404, b"")

        def do_POST(self) -> None:
            u = urlparse(self.path)
            try:
                if u.path == "/upload":
                    name = unquote(parse_qs(u.query).get("name", ["upload"])[0])
                    return self._json(200, studio.upload(name, self._body()))
                data = json.loads(self._body() or b"{}")
                if u.path == "/chat":
                    text = str(data.get("text", "")).strip()
                    if not text:
                        return self._json(400, {"error": "empty"})
                    return self._json(200 if studio.send(text) else 409, {"busy": studio.busy})
                if u.path == "/stop":
                    studio.halt()
                    return self._json(200, {})
                if u.path == "/confirm":
                    studio.resolve(str(data.get("id")), bool(data.get("ok")))
                    return self._json(200, {})
                if u.path == "/page":
                    return self._json(200, {"page": studio.add_page()})
                if u.path == "/edit":
                    op = str(data.pop("op", ""))
                    return self._json(200, studio.edit(op, **data))
                if u.path == "/memory":
                    op = str(data.pop("op", ""))
                    if op == "remember":
                        r = studio.memory_remember(str(data["key"]), data.get("value"), str(data.get("source") or "user (studio)"))
                    elif op == "forget":
                        r = studio.memory_forget(str(data["key"]))
                    else:
                        raise ValueError(f"unknown memory op {op!r}")
                    return self._json(200, {**r, "entries": studio.memory.items()})
            except Exception as e:
                return self._json(400, {"error": f"{type(e).__name__}: {e}"})
            self._send(404, b"")

        def _events(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            q = studio.subscribe()
            try:
                while True:
                    try:
                        ev = q.get(timeout=15)
                        self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode())
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                studio.unsubscribe(q)

    return H


def serve(studio: Studio, port: int = 8765) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(studio))
    srv.daemon_threads = True
    return srv
