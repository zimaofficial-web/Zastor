"""Settings, read from the environment and a private .env file that is NOT in the repository.

Looked up in order: the file named by ZASTOR_ENV_FILE, else ./.env. Lines are KEY=value; # starts a comment.
Variables already set in the environment win. Keys are never printed: `Settings.__repr__` hides them.
"""

import os
import stat

FALLBACKS = ("none", "gemini", "anthropic")


def read_env_file(path):
    """{KEY: value} from a .env file; {} when it does not exist. Never raises on a missing file."""
    values = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return values
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


class Settings:
    """What the assistant is configured with. The fallback provider is `none` unless the owner sets it."""

    def __init__(self, environ=None, env_file=None):
        environ = os.environ if environ is None else environ
        path = env_file or environ.get("ZASTOR_ENV_FILE") or ".env"
        merged = read_env_file(path)
        merged.update(environ)
        self.warnings = []
        if os.path.exists(path):
            try:
                if os.name == "posix" and os.stat(path).st_mode & (stat.S_IRWXG | stat.S_IRWXO):
                    self.warnings.append(f"{path} can be read by other users: run chmod 600 {path}")
            except OSError:
                pass
        self.fallback = merged.get("ZASTOR_FALLBACK", "none").strip().lower() or "none"
        if self.fallback not in FALLBACKS:
            raise ValueError(f"ZASTOR_FALLBACK must be one of {', '.join(FALLBACKS)}")
        self.gemini_key = merged.get("GEMINI_API_KEY", "")
        self.gemini_model = merged.get("ZASTOR_GEMINI_MODEL", "gemini-flash-lite-latest")
        self.anthropic_key = merged.get("ANTHROPIC_API_KEY", "")
        self.anthropic_model = merged.get("ZASTOR_ANTHROPIC_MODEL", "claude-opus-5-5")
        self.anthropic_effort = merged.get("ZASTOR_ANTHROPIC_EFFORT", "medium")
        self.anthropic_refusal_fallback = merged.get("ZASTOR_ANTHROPIC_REFUSAL_FALLBACK", "1") != "0"
        self.fallback_max_tokens = int(merged.get("ZASTOR_FALLBACK_MAX_TOKENS", "1500"))
        self.fallback_timeout = float(merged.get("ZASTOR_FALLBACK_TIMEOUT", "30"))
        self.zima_token = merged.get("ZASTOR_TOKEN", "")
        self.telegram_token = merged.get("TELEGRAM_BOT_TOKEN", "")
        self.telegram_owner_id = merged.get("TELEGRAM_OWNER_ID", "")
        self.open_hosts = tuple(h.strip() for h in merged.get("ZASTOR_OPEN_HOSTS", "").split(",") if h.strip())

    def __repr__(self):
        return (f"Settings(fallback={self.fallback!r}, gemini_key={'set' if self.gemini_key else 'unset'}, "
                f"anthropic_key={'set' if self.anthropic_key else 'unset'}, "
                f"zima_token={'set' if self.zima_token else 'unset'}, telegram={'set' if self.telegram_token else 'unset'})")
