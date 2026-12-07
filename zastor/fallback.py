"""The fallback interface (milestone 5): an external model that may answer when Zastor has no source.

Rules (see docs/DATA.md and docs/DESIGN.md):
  * OFF by default (`ZASTOR_FALLBACK=none`). Nothing is ever sent unless the owner configured a provider AND
    the user allowed the fallback for that request.
  * One interface, swappable providers. Today: Gemini (standard library only, ported from the launcher
    backend) and Anthropic (the official SDK, imported only when used, so the core stays dependency-free).
  * Keys come from the environment or an untracked .env, travel in a request HEADER (never a URL), and never
    appear in an error message, a repr or a log line.
  * A fallback answer is TEXT. It can never run anything, and it is never used as training data.
"""

import json
import socket
import urllib.error
import urllib.request


class ProviderError(Exception):
    """A provider failed. `code` is one of: no_provider_key, rate_limited, timeout, network, refused,
    bad_model_output. The message is plain text and never contains a key."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class Provider:
    name = "none"

    def complete(self, system, message):          # pragma: no cover - interface
        raise NotImplementedError


GEMINI_API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class Gemini(Provider):
    name = "gemini"

    def __init__(self, key, model="gemini-flash-lite-latest", timeout=30.0, max_tokens=1500, opener=None):
        self._key, self.model, self.timeout, self.max_tokens = key, model, timeout, max_tokens
        self._open = opener or urllib.request.urlopen

    def __repr__(self):
        return f"Gemini(model={self.model!r}, key={'set' if self._key else 'unset'})"

    def complete(self, system, message):
        if not self._key:
            raise ProviderError("no_provider_key", "No Gemini key is configured.")
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": message}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": self.max_tokens},
        }
        request = urllib.request.Request(
            GEMINI_API.format(model=self.model),
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": self._key},   # header, not URL
            method="POST",
        )
        try:
            with self._open(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                raise ProviderError("rate_limited", "Gemini is busy (rate limit). Try again in a minute.") from None
            if e.code in (401, 403):
                raise ProviderError("no_provider_key", "Gemini refused the API key.") from None
            raise ProviderError("network", f"Gemini answered with an error ({e.code}).") from None
        except (socket.timeout, TimeoutError):
            raise ProviderError("timeout", "Gemini took too long to answer.") from None
        except (urllib.error.URLError, OSError):
            raise ProviderError("network", "No internet connection to Gemini.") from None
        except ValueError:
            raise ProviderError("bad_model_output", "Gemini sent something unreadable.") from None
        try:
            candidate = data["candidates"][0]
            text = "".join(part.get("text", "") for part in candidate["content"]["parts"]).strip()
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ProviderError("refused", "Gemini sent no answer.") from None
        if not text:
            raise ProviderError("refused", "Gemini sent no answer.")
        return text


class AnthropicProvider(Provider):
    """Claude through the official SDK (`pip install anthropic`). The SDK is imported on first use.

    `client` and `sdk` can be injected (tests); otherwise the SDK builds the client from the key given here,
    or, with no key, from the environment / `ant auth login` as the SDK normally does."""

    name = "anthropic"

    def __init__(self, key="", model="claude-opus-5-5", effort="medium", max_tokens=1500, timeout=30.0,
                 refusal_fallback=True, client=None, sdk=None):
        self.model, self.effort, self.max_tokens, self.timeout = model, effort, max_tokens, timeout
        self.refusal_fallback = refusal_fallback
        self._key, self._client, self._sdk = key, client, sdk

    def __repr__(self):
        return f"AnthropicProvider(model={self.model!r}, key={'set' if self._key else 'unset'})"

    def _load(self):
        if self._sdk is None:
            try:
                import anthropic
            except ImportError:
                raise ProviderError("no_provider_key",
                                    "The Anthropic SDK is not installed (pip install anthropic).") from None
            self._sdk = anthropic
        if self._client is None:
            kwargs = {"timeout": self.timeout}
            if self._key:
                kwargs["api_key"] = self._key
            self._client = self._sdk.Anthropic(**kwargs)
        return self._client

    def _create(self, client, system, message, with_fallbacks):
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=system,
                      messages=[{"role": "user", "content": message}],
                      output_config={"effort": self.effort})
        if with_fallbacks:                       # a policy decline is re-run on a fallback model by the server
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
            return client.beta.messages.create(**kwargs)
        return client.messages.create(**kwargs)

    def complete(self, system, message):
        client = self._load()
        sdk = self._sdk
        try:
            try:
                response = self._create(client, system, message, self.refusal_fallback)
            except TypeError:                    # an SDK too old to know `fallbacks`: ask without it
                if not self.refusal_fallback:
                    raise
                response = self._create(client, system, message, False)
        except sdk.AuthenticationError:
            raise ProviderError("no_provider_key", "Anthropic refused the credentials.") from None
        except sdk.PermissionDeniedError:
            raise ProviderError("no_provider_key", "Anthropic denied permission for this request.") from None
        except sdk.RateLimitError:
            raise ProviderError("rate_limited", "Anthropic is busy (rate limit). Try again in a minute.") from None
        except sdk.APITimeoutError:
            raise ProviderError("timeout", "Anthropic took too long to answer.") from None
        except sdk.APIConnectionError:
            raise ProviderError("network", "No internet connection to Anthropic.") from None
        except sdk.APIStatusError as e:
            raise ProviderError("network", f"Anthropic answered with an error ({e.status_code}).") from None
        if getattr(response, "stop_reason", None) == "refusal":
            raise ProviderError("refused", "The fallback model declined to answer that.")
        text = "".join(b.text for b in response.content if getattr(b, "type", None) == "text").strip()
        if not text:
            raise ProviderError("bad_model_output", "Anthropic sent no text answer.")
        return text


def make_provider(settings, **inject):
    """The configured provider, or None when the fallback is off. Raises ValueError for a missing key."""
    if settings.fallback == "none":
        return None
    if settings.fallback == "gemini":
        if not settings.gemini_key:
            raise ValueError("ZASTOR_FALLBACK=gemini but GEMINI_API_KEY is not set")
        return Gemini(settings.gemini_key, settings.gemini_model, settings.fallback_timeout,
                      settings.fallback_max_tokens, **inject)
    return AnthropicProvider(settings.anthropic_key, settings.anthropic_model, settings.anthropic_effort,
                             settings.fallback_max_tokens, settings.fallback_timeout,
                             settings.anthropic_refusal_fallback, **inject)
