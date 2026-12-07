"""Actions: what Zima may *propose*, never do.

Rules (from the owner): nothing is run; a sensitive action only produces a prefilled screen that the user opens
and confirms. So this module returns a `Proposal` (a label and a URI such as mailto:, sms:, tel:, https:) and has
no code path that executes anything, sends anything or touches the network.

Proposals come only from an explicit command the user typed (`parse_command`). Model output and retrieved text
are never parsed for actions, so a poisoned document or a fallback answer cannot trigger one.
"""

import re
from dataclasses import dataclass
from urllib.parse import quote, urlsplit

MAX_BODY = 1000
PHONE = re.compile(r"^\+?[0-9][0-9 ().-]{2,24}$")
EMAIL = re.compile(r"^[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,190}\.[A-Za-z]{2,24}$")
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


class ActionError(ValueError):
    pass


@dataclass(frozen=True)
class Proposal:
    kind: str
    label: str
    uri: str
    needs_confirmation: bool = True   # always True: the user confirms on the screen that opens

    def to_dict(self):
        return {"kind": self.kind, "label": self.label, "uri": self.uri,
                "needs_confirmation": self.needs_confirmation}


def _text(value, what, limit=MAX_BODY):
    value = (value or "").strip()
    if len(value) > limit:
        raise ActionError(f"{what} is too long")
    if CONTROL.search(value):
        raise ActionError(f"{what} has control characters")
    return value


def dial(number):
    number = _text(number, "number", 30)
    if not PHONE.match(number):
        raise ActionError("that does not look like a phone number")
    return Proposal("dial", f"Call {number}", "tel:" + quote(re.sub(r"[ ().-]", "", number), safe="+"))


def compose_sms(number, body=""):
    number = _text(number, "number", 30)
    if not PHONE.match(number):
        raise ActionError("that does not look like a phone number")
    body = _text(body, "message")
    uri = "sms:" + quote(re.sub(r"[ ().-]", "", number), safe="+")
    if body:
        uri += "?body=" + quote(body, safe="")
    return Proposal("compose_sms", f"Text {number}", uri)


def compose_email(to, subject="", body=""):
    to = _text(to, "address", 254)
    if not EMAIL.match(to):
        raise ActionError("that does not look like an email address")
    subject, body = _text(subject, "subject", 200), _text(body, "message")
    parts = []
    if subject:
        parts.append("subject=" + quote(subject, safe=""))
    if body:
        parts.append("body=" + quote(body, safe=""))
    return Proposal("compose_email", f"Email {to}", "mailto:" + quote(to, safe="@") + ("?" + "&".join(parts) if parts else ""))


def open_url(url, allowed_hosts=()):
    """https only, and only hosts the owner listed (ZASTOR_OPEN_HOSTS). Default: none, so this is off."""
    url = _text(url, "link", 500)
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise ActionError("only plain https links are allowed")
    if parts.hostname.lower() not in {h.lower() for h in allowed_hosts}:
        raise ActionError("that site is not on the allow-list")
    return Proposal("open_url", f"Open {parts.hostname}", url)


def parse_command(text, allowed_hosts=()):
    """A Proposal if `text` is an explicit action command, None if it is not a command, ActionError if it is
    a command that is malformed or not allowed. Commands:
        /call <number>   /sms <number> <message>   /email <address> <subject> | <message>   /open <https link>
    """
    text = (text or "").strip()
    if not text.startswith("/"):
        return None
    cmd, _, rest = text.partition(" ")
    cmd, rest = cmd.lower(), rest.strip()
    if cmd == "/call":
        return dial(rest)
    if cmd == "/sms":
        number, _, body = rest.partition(" ")
        return compose_sms(number, body)
    if cmd == "/email":
        to, _, tail = rest.partition(" ")
        subject, _, body = tail.partition("|")
        return compose_email(to, subject, body)
    if cmd == "/open":
        return open_url(rest, allowed_hosts)
    return None
