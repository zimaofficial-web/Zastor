"""Desktop front end: a terminal chat against the local Zima API (127.0.0.1 only).

- Talks only to 127.0.0.1, sends the token only as a header, follows no redirects (http.client does not).
- Plain text goes to Zastor's own sources. `/outside <question>` lets that one question go to the fallback model.
- `/call`, `/sms`, `/email`, `/open` show a proposal. On a computer only `mailto:` and `https:` can be opened, and
  only after you answer y; nothing is opened on its own and answers are never parsed for actions.
"""

import http.client
import json

HELP = ("Type a question. /outside <question> lets one question go to the outside model. "
        "/call /sms /email /open prepare an action for you to confirm. /quit leaves.")
OPENABLE = ("mailto:", "https://")


class ChatError(Exception):
    pass


class Client:
    def __init__(self, token, port=8765, timeout=60, connection=None):
        if not token or len(token) < 16:
            raise ChatError("Set ZASTOR_TOKEN (16+ characters) in your environment or .env")
        self._token, self.port, self.timeout = token, port, timeout
        self._connection = connection or (lambda: http.client.HTTPConnection("127.0.0.1", port, timeout=timeout))

    def __repr__(self):
        return f"Client(port={self.port})"

    def post(self, path, body):
        conn = self._connection()
        try:
            conn.request("POST", path, json.dumps(body).encode(),
                         {"Authorization": "Bearer " + self._token, "Content-Type": "application/json"})
            r = conn.getresponse()
            raw = r.read(64 * 1024)
            try:
                data = json.loads(raw or b"{}")
            except ValueError:
                data = {}
            if r.status == 401:
                raise ChatError("Wrong Zastor token")
            if r.status != 200:
                raise ChatError(data.get("error", f"Zastor error {r.status}"))
            return data
        except OSError:
            raise ChatError(f"Zastor is not reachable on 127.0.0.1:{self.port} (is scripts/serve.py running?)") from None
        finally:
            conn.close()


def format_answer(out):
    lines = [out["text"]]
    for c in out.get("citations", []):
        lines.append(f"  [{c['n']}] {c.get('title') or c.get('source')} ({c.get('source')}, {c.get('license')})")
    lines.append(f"[from: {out['source']} | confidence {out['confidence']:.2f} | {out['reason']}]")
    sent = out.get("sent_to_fallback")
    if sent:
        lines.append(f"[sent to {sent['provider']}: the question and {sent['passages']} passage(s), "
                     f"{sent['private_passages']} private]")
    return "\n".join(lines)


def handle(line, client, out=print, confirm=input, opener=None):
    """Process one line. Returns False to leave, True to go on."""
    line = line.strip()
    if not line:
        return True
    if line in ("/quit", "/exit"):
        return False
    if line in ("/help", "/start"):
        out(HELP)
        return True
    try:
        head = line.split(" ", 1)[0].lower()
        if head in ("/call", "/sms", "/email", "/open"):
            p = client.post("/v1/action", {"text": line})["proposal"]
            out(f"{p['label']}\n  {p['uri']}")
            if p["uri"].startswith(OPENABLE) and opener is not None:
                if confirm("Open this on your computer? [y/N] ").strip().lower() == "y":
                    opener(p["uri"])
            else:
                out("  (Not opened: open it on your phone and confirm there.)")
        elif head == "/outside":
            q = line[len("/outside"):].strip()
            out(format_answer(client.post("/v1/ask", {"question": q, "allow_fallback": True})))
        elif line.startswith("/"):
            out("Unknown command. " + HELP)
        else:
            out(format_answer(client.post("/v1/ask", {"question": line})))
    except ChatError as e:
        out(str(e))
    return True


def run(client, *, read=input, out=print, confirm=input, opener=None):
    out("Zima (Zastor). " + HELP)
    while True:
        try:
            line = read("> ")
        except (EOFError, KeyboardInterrupt):
            out("")
            return
        if not handle(line, client, out, confirm, opener):
            return
