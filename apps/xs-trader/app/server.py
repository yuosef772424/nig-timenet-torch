"""The page and its small API, on this phone only (127.0.0.1). Every request needs the secret of the link; a request made by
another site's page is refused."""
import contextlib
import json
import secrets
import sys
import threading
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, parse_qsl, urlsplit

from .desk import HOME, Desk, amount, now, read, write
from .exchange import Refused, Unknown
from .models import TIMED
from .past import check
from .sizing import valid

PAGE = Path(__file__).parent / "web" / "index.html"


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address) -> None:
        """A page that was closed or reloaded before its answer came is no fault; anything else is printed."""
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def secret() -> str:
    f = HOME / "link.json"
    if not f.exists():
        write(f, {"key": secrets.token_urlsafe(24)}, private=True)
    return read(f, {})["key"]


def serve(desk: Desk, port: int, key: str) -> Server:
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Page(BaseHTTPRequestHandler):
        def log_message(self, *a) -> None:
            pass

        def answer(self, code: int, body: bytes, kind: str = "application/json; charset=utf-8", **head) -> None:
            self.send_response(code)
            for k, v in {"Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": "no-store",
                         "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer", "X-Content-Type-Options": "nosniff",
                         "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                                                    "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'",
                         **head}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def say(self, d, code: int = 200) -> None:
            self.answer(code, json.dumps(d, ensure_ascii=False).encode())

        def allowed(self) -> bool:
            if self.headers.get("Host") not in hosts:
                return False
            jar = cookies.SimpleCookie(self.headers.get("Cookie") or "")
            return "xs" in jar and secrets.compare_digest(jar["xs"].value.encode(), key.encode())

        def do_GET(self) -> None:
            u = urlsplit(self.path)
            given = parse_qs(u.query).get("k", [""])[0]
            if u.path == "/" and given and self.headers.get("Host") in hosts and secrets.compare_digest(given.encode(), key.encode()):
                cookie = f"xs={key}; HttpOnly; SameSite=Strict; Path=/; Max-Age=31536000"
                return self.answer(303, b"", Location="/", **{"Set-Cookie": cookie})
            if not self.allowed():
                return self.answer(403, "افتح الرابط الكامل الذي ظهر في Termux".encode(), "text/plain; charset=utf-8")
            if u.path == "/":
                return self.answer(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                return self.say(desk.view(60 if u.query == "old" else 0))
            if u.path == "/api/signal":
                return self.say(desk.offered())
            if u.path == "/api/past":
                return self.say(desk.past.result(parse_qs(u.query).get("key", [""])[0]))
            if u.path == "/api/tests":
                return self.say(desk.lib.store.tests())
            if u.path == "/api/chart":
                try:
                    q = dict(parse_qsl(u.query))
                    return self.say(desk.chart(q["coin"], int(q["from"]), int(q["to"])))
                except (ValueError, KeyError, Refused, Unknown) as e:
                    return self.say({"error": str(e)}, 400)
            self.say({"error": "?"}, 404)

        def do_POST(self) -> None:
            origin = self.headers.get("Origin")
            if not self.allowed() or origin not in {f"http://{h}" for h in hosts} or "json" not in (self.headers.get("Content-Type") or ""):
                return self.say({"error": "مرفوض"}, 403)
            try:
                size = int(self.headers.get("Content-Length") or 0)
                d = json.loads(self.rfile.read(size)) if 0 < size < 100_000 else {}
                self.say(self.act(urlsplit(self.path).path, d))
            except (ValueError, Refused, Unknown, KeyError, TypeError) as e:
                self.say({"error": str(e)}, 400)

        def act(self, path: str, d: dict):
            if path == "/api/refresh":
                make = desk.scan if desk.settings["model"] in TIMED else desk.make_signal
                threading.Thread(target=quiet, args=(make,), daemon=True).start()
                return {}
            if path == "/api/past":
                first, last, how = str(d["first"]), str(d["last"]), valid(desk.settings | d)
                if d.get("capital"):
                    how["capital"] = amount("capital", d["capital"])
                check(first, last, now())
                desk.begin("past", "بدء الاختبار")
                threading.Thread(target=desk.look_back, args=(first, last, how), daemon=True).start()
                return {}
            if path == "/api/plan":
                return desk.plan([str(c) for c in d["coins"]])
            if path == "/api/execute":
                return desk.execute(str(d["id"]), str(d.get("word", "")))
            if path == "/api/close":
                return desk.close(str(d["id"])) or {}
            if path == "/api/watch":
                return desk.watch() or {}
            if path == "/api/settings":
                return desk.set(d) or {}
            raise ValueError("?")

    return Server(("127.0.0.1", port), Page)


def quiet(f) -> None:
    with contextlib.suppress(Exception):                           # shown on the page through ``desk.job``
        f()
