"""Patterns that look like real credentials. Used by the repository scan and by the data pipeline.

Zastor is a public repository: a key must never be committed, and must never end up in training text
(a model can repeat what it was trained on).
"""

import re

PATTERNS = {
    "google_api_key": re.compile(r"AIza[0-9A-Za-z_\-]{35}"),
    "secret_key_sk": re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"),
    "telegram_bot_token": re.compile(r"\b\d{8,10}:[A-Za-z0-9_\-]{35}\b"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}"),
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private_key_block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "assigned_secret": re.compile(
        r"""(?ix)\b(?:api[_-]?key|token|secret|password|passwd)\b["']?\s*[=:]\s*["']?([A-Za-z0-9_\-/+=.]{24,})"""
    ),
}

_PLACEHOLDER_WORDS = ("your", "example", "placeholder", "paste", "xxxx", "changeme", "dummy", "fake")


def find_secrets(text):
    """Names of the credential patterns found in `text` (empty list when clean)."""
    found = []
    for name, pattern in PATTERNS.items():
        for match in pattern.finditer(text):
            if name == "assigned_secret":
                value = match.group(1).lower()
                if any(word in value for word in _PLACEHOLDER_WORDS):
                    continue
            found.append(name)
            break
    return found
