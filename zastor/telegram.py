"""Telegram front end: the owner's private chat only, text only.

Only a message from the numeric user id in TELEGRAM_OWNER_ID, in a private chat, is answered. Everyone else is
ignored without a reply (a reply would confirm the bot exists). Replies are plain text (no markup, no files).
`/outside <question>` lets that one question go to the fallback model; plain text never does. Actions come back
as proposals written out as text for the owner to open on their phone: nothing runs. The bot token comes
from the environment or the untracked .env, never from the repository.
"""

import json
import urllib.parse
import urllib.request

from . import actions

MAX_REPLY = 3500
HELP = ("Ask me a question. /outside <question> lets one question go to the outside model. "
        "/call, /sms, /email, /open prepare an action for you to confirm.")


class TelegramBot:
    def __init__(self, token, owner_id, api, *, call=None, timeout=30):
        if not token or not owner_id:
            raise ValueError("TELEGRAM_BOT_TOKEN and TELEGRAM_OWNER_ID are both required")
        self.owner_id, self.api, self.timeout = int(owner_id), api, timeout
        self._token = token
        self.call = call or self._http_call
        self.offset = 0
        self.ignored = 0

    def __repr__(self):
        return f"TelegramBot(owner_id={self.owner_id})"

    def _http_call(self, method, params):
        url = f"https://api.telegram.org/bot{self._token}/{method}"
        data = urllib.parse.urlencode(params).encode()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=self.timeout + 10) as r:
                return json.loads(r.read())
        except Exception as e:   # never include the URL: it holds the token
            raise RuntimeError(f"telegram {method} failed: {type(e).__name__}") from None

    def handle_text(self, text):
        text = (text or "").strip()
        if text in ("/start", "/help"):
            return HELP
        if text.startswith("/") and text.split(" ", 1)[0].lower() in ("/call", "/sms", "/email", "/open"):
            status, out = self.api.action({"text": text})
            if status != 200:
                return out["error"]
            p = out["proposal"]
            return f"{p['label']}\n{p['uri']}\n(Nothing was done. Open it on your phone and confirm there.)"
        flags = {}
        if text.lower().startswith("/outside "):
            text, flags = text[9:], {"allow_fallback": True}
        elif text.startswith("/"):
            return "Unknown command. " + HELP
        status, out = self.api.ask({"question": text, **flags})
        if status != 200:
            return out["error"]
        reply = out["text"]
        for c in out["citations"]:
            reply += f"\n[{c['n']}] {c['title'] or c['source']}"
        if out["used_fallback"]:
            reply += "\n(answered by the outside model)"
        return reply[:MAX_REPLY]

    def process(self, update):
        """Handle one update; returns the reply it sent, or None when it was ignored."""
        msg = update.get("message") or {}
        sender, chat = msg.get("from") or {}, msg.get("chat") or {}
        text = msg.get("text")
        if sender.get("id") != self.owner_id or chat.get("type") != "private" or not isinstance(text, str):
            self.ignored += 1
            return None
        reply = self.handle_text(text)
        self.call("sendMessage", {"chat_id": chat["id"], "text": reply})
        return reply

    def poll_once(self):
        res = self.call("getUpdates", {"offset": self.offset, "timeout": self.timeout, "allowed_updates": '["message"]'})
        for u in res.get("result", []):
            self.offset = max(self.offset, u["update_id"] + 1)
            self.process(u)
        return len(res.get("result", []))
