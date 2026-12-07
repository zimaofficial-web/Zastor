"""The local Zima API: POST /v1/ask and POST /v1/action, on this computer only.

- Binds to 127.0.0.1 (or ::1). A non-loopback address is refused outright; opening it up needs a code review.
- Every request needs `Authorization: Bearer <ZASTOR_TOKEN>` (compared in constant time). No token, no server.
- Rejects requests that carry an `Origin` header (a web page in a browser) or a Host that is not loopback
  (DNS rebinding). No CORS headers are sent. Bodies are small JSON.
- Answers are text. Actions come back only as proposals (see actions.py); the server runs nothing.
- Private notes and the fallback are used only when the server was started with them allowed AND the request
  asks for them.
"""

import hmac
import ipaddress
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import actions

MAX_BODY = 16 * 1024
MIN_TOKEN = 16
LOOPBACK_NAMES = {"localhost", "127.0.0.1", "::1", "[::1]"}


def check_bind(host):
    try:
        if not ipaddress.ip_address(host).is_loopback:
            raise ValueError
    except ValueError:
        raise ValueError(f"refusing to bind to {host!r}: Zima's API only listens on 127.0.0.1 or ::1") from None


def _host_ok(header):
    if not header:
        return False
    name = header.rsplit(":", 1)[0] if not header.endswith("]") and header.count(":") == 1 else header
    return name.lower() in LOOPBACK_NAMES or name.lower().startswith("[::1]")


def answer_to_dict(a):
    return {"text": a.text, "source": a.source, "reason": a.reason, "confidence": round(a.confidence, 3),
            "citations": a.citations, "used_fallback": a.used_fallback, "sent_to_fallback": a.sent_to_fallback}


class ZimaAPI:
    """The logic, separate from HTTP so it can be tested directly."""

    def __init__(self, assistant, *, allow_private=False, open_hosts=()):
        self.assistant, self.allow_private, self.open_hosts = assistant, allow_private, tuple(open_hosts)

    def ask(self, body):
        q = body.get("question")
        if not isinstance(q, str):
            return 400, {"error": "question must be text"}
        flags = {k: body.get(k, False) is True for k in ("search_private", "allow_fallback", "allow_private_to_fallback")}
        if not self.allow_private:
            flags["search_private"] = flags["allow_private_to_fallback"] = False
        return 200, answer_to_dict(self.assistant.ask(q, **flags))

    def action(self, body):
        text = body.get("text")
        if not isinstance(text, str):
            return 400, {"error": "text must be text"}
        try:
            proposal = actions.parse_command(text, self.open_hosts)
        except actions.ActionError as e:
            return 400, {"error": str(e)}
        if proposal is None:
            return 400, {"error": "not an action command: use /call, /sms, /email or /open"}
        return 200, {"proposal": proposal.to_dict()}


def make_handler(api, token):
    token_bytes = token.encode()

    class Handler(BaseHTTPRequestHandler):
        server_version = "Zima"
        sys_version = ""

        def log_message(self, *a):   # no request lines in logs: they could hold questions
            pass

        def _send(self, status, payload):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def _guard(self):
            if self.headers.get("Origin") is not None:
                self._send(403, {"error": "browser requests are not accepted"}); return False
            if not _host_ok(self.headers.get("Host")):
                self._send(403, {"error": "bad host"}); return False
            return True

        def do_GET(self):
            if not self._guard():
                return
            if self.path == "/v1/health":
                return self._send(200, {"ok": True})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._guard():
                return
            given = (self.headers.get("Authorization") or "").removeprefix("Bearer ").encode()
            if not hmac.compare_digest(given, token_bytes):
                return self._send(401, {"error": "unauthorized"})
            if self.path not in ("/v1/ask", "/v1/action"):
                return self._send(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self._send(411, {"error": "length required"})
            if length < 0 or length > MAX_BODY:
                return self._send(413, {"error": "too large"})
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                return self._send(400, {"error": "body must be a JSON object"})
            status, payload = (api.ask if self.path == "/v1/ask" else api.action)(body)
            self._send(status, payload)

    return Handler


def make_server(api, token, host="127.0.0.1", port=8765):
    check_bind(host)
    if not token or len(token) < MIN_TOKEN:
        raise ValueError(f"ZASTOR_TOKEN must be set and at least {MIN_TOKEN} characters")
    return ThreadingHTTPServer((host, port), make_handler(api, token))
