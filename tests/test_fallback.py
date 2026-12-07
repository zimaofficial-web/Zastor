import json
import os
import socket
import stat
import sys
import tempfile
import unittest
import urllib.error
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zastor.config import Settings, read_env_file  # noqa: E402
from zastor.fallback import AnthropicProvider, Gemini, ProviderError, make_provider  # noqa: E402

KEY = "test-key-" + "k" * 24          # not a real key; built from pieces so it is obviously fake


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8") if not isinstance(self.payload, bytes) else self.payload


def gemini_ok(text="Paris."):
    return {"candidates": [{"content": {"parts": [{"text": text}]}}]}


class GeminiTest(unittest.TestCase):
    def provider(self, opener, key=KEY):
        return Gemini(key, "gemini-test", timeout=5, max_tokens=100, opener=opener)

    def test_request_shape_and_key_in_header_not_url(self):
        seen = {}

        def opener(request, timeout):
            seen["request"], seen["timeout"] = request, timeout
            return FakeResponse(gemini_ok("Bonjour."))

        self.assertEqual(self.provider(opener).complete("SYSTEM", "QUESTION"), "Bonjour.")
        req = seen["request"]
        self.assertNotIn(KEY, req.full_url)
        self.assertIn("gemini-test:generateContent", req.full_url)
        self.assertEqual(req.get_header("X-goog-api-key"), KEY)
        body = json.loads(req.data)
        self.assertEqual(body["systemInstruction"]["parts"][0]["text"], "SYSTEM")
        self.assertEqual(body["contents"][0]["parts"][0]["text"], "QUESTION")
        self.assertEqual(body["generationConfig"]["maxOutputTokens"], 100)
        self.assertEqual(seen["timeout"], 5)

    def test_errors_become_plain_codes_and_never_contain_the_key(self):
        def http(code):
            return urllib.error.HTTPError("https://x", code, "msg", {}, None)

        cases = [(http(429), "rate_limited"), (http(401), "no_provider_key"), (http(403), "no_provider_key"),
                 (http(500), "network"), (socket.timeout(), "timeout"), (TimeoutError(), "timeout"),
                 (urllib.error.URLError("down"), "network"), (ConnectionResetError(), "network")]
        for exc, code in cases:
            def opener(request, timeout, exc=exc):
                raise exc
            with self.assertRaises(ProviderError) as ctx:
                self.provider(opener).complete("s", "m")
            self.assertEqual(ctx.exception.code, code, repr(exc))
            self.assertNotIn(KEY, str(ctx.exception))

    def test_unreadable_or_empty_answers(self):
        for payload, code in [(b"not json", "bad_model_output"), ({}, "refused"), ({"candidates": []}, "refused"),
                              (gemini_ok("   "), "refused")]:
            with self.assertRaises(ProviderError) as ctx:
                self.provider(lambda r, timeout, p=payload: FakeResponse(p)).complete("s", "m")
            self.assertEqual(ctx.exception.code, code)

    def test_no_key_means_no_request(self):
        called = []
        with self.assertRaises(ProviderError) as ctx:
            self.provider(lambda r, timeout: called.append(1), key="").complete("s", "m")
        self.assertEqual(ctx.exception.code, "no_provider_key")
        self.assertEqual(called, [])

    def test_repr_hides_the_key(self):
        self.assertNotIn(KEY, repr(self.provider(None)))


# A stand-in for the anthropic module with the same exception hierarchy as the real SDK.
class _APIError(Exception):
    pass


class _APIConnectionError(_APIError):
    pass


class _APITimeoutError(_APIConnectionError):
    pass


class _APIStatusError(_APIError):
    def __init__(self, status_code=500):
        super().__init__("status")
        self.status_code = status_code


class _Auth(_APIStatusError):
    pass


class _Perm(_APIStatusError):
    pass


class _Rate(_APIStatusError):
    pass


SDK = SimpleNamespace(APIConnectionError=_APIConnectionError, APITimeoutError=_APITimeoutError,
                      APIStatusError=_APIStatusError, AuthenticationError=_Auth, PermissionDeniedError=_Perm,
                      RateLimitError=_Rate)


class FakeMessages:
    def __init__(self, outcome, log):
        self.outcome, self.log = outcome, log

    def create(self, **kwargs):
        self.log.append(kwargs)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        if callable(self.outcome):
            return self.outcome(kwargs)
        return self.outcome


def fake_client(outcome):
    log = []
    return SimpleNamespace(messages=FakeMessages(outcome, log), beta=SimpleNamespace(messages=FakeMessages(outcome, log))), log


def reply(*blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason)


def text(t):
    return SimpleNamespace(type="text", text=t)


def thinking(t):
    return SimpleNamespace(type="thinking", thinking=t)


class AnthropicTest(unittest.TestCase):
    def provider(self, client, **kw):
        return AnthropicProvider(KEY, client=client, sdk=SDK, **kw)

    def test_request_uses_the_documented_parameters(self):
        client, log = fake_client(reply(text("Paris.")))
        self.assertEqual(self.provider(client).complete("SYS", "MSG"), "Paris.")
        (call,) = log
        self.assertEqual(call["model"], "claude-opus-5-5")
        self.assertEqual(call["system"], "SYS")
        self.assertEqual(call["messages"], [{"role": "user", "content": "MSG"}])
        self.assertEqual(call["output_config"], {"effort": "medium"})
        self.assertEqual(call["max_tokens"], 1500)
        self.assertEqual(call["fallbacks"], "default")
        self.assertEqual(call["betas"], ["server-side-fallback-2026-07-01"])
        self.assertNotIn("thinking", call)                  # thinking is always on for this model: not sent
        self.assertNotIn("temperature", call)               # sampling parameters are rejected by current models

    def test_refusal_fallback_can_be_turned_off(self):
        client, log = fake_client(reply(text("ok")))
        self.provider(client, refusal_fallback=False).complete("s", "m")
        self.assertNotIn("fallbacks", log[0])
        self.assertNotIn("betas", log[0])

    def test_an_old_sdk_without_fallbacks_is_retried_without_them(self):
        calls = []

        def outcome(kwargs):
            calls.append(kwargs)
            if "fallbacks" in kwargs:
                raise TypeError("unexpected keyword argument 'fallbacks'")
            return reply(text("fine"))

        client, _ = fake_client(outcome)
        self.assertEqual(self.provider(client).complete("s", "m"), "fine")
        self.assertEqual(len(calls), 2)

    def test_only_text_blocks_are_returned(self):
        client, _ = fake_client(reply(thinking("secret reasoning"), text("Answer "), text("here.")))
        self.assertEqual(self.provider(client).complete("s", "m"), "Answer here.")

    def test_refusal_and_empty_answers_are_errors(self):
        client, _ = fake_client(reply(text("partial"), stop_reason="refusal"))
        with self.assertRaises(ProviderError) as ctx:
            self.provider(client).complete("s", "m")
        self.assertEqual(ctx.exception.code, "refused")
        client, _ = fake_client(reply(thinking("only thinking")))
        with self.assertRaises(ProviderError) as ctx:
            self.provider(client).complete("s", "m")
        self.assertEqual(ctx.exception.code, "bad_model_output")

    def test_sdk_errors_map_to_codes_without_leaking_the_key(self):
        cases = [(_Auth(401), "no_provider_key"), (_Perm(403), "no_provider_key"), (_Rate(429), "rate_limited"),
                 (_APITimeoutError(), "timeout"), (_APIConnectionError(), "network"), (_APIStatusError(500), "network")]
        for exc, code in cases:
            client, _ = fake_client(exc)
            with self.assertRaises(ProviderError) as ctx:
                self.provider(client).complete("s", "m")
            self.assertEqual(ctx.exception.code, code, type(exc).__name__)
            self.assertNotIn(KEY, str(ctx.exception))

    def test_missing_sdk_is_a_plain_error(self):
        saved = sys.modules.get("anthropic", "absent")
        sys.modules["anthropic"] = None                      # makes `import anthropic` raise ImportError
        try:
            with self.assertRaises(ProviderError) as ctx:
                AnthropicProvider(KEY).complete("s", "m")
        finally:
            if saved == "absent":
                del sys.modules["anthropic"]
            else:
                sys.modules["anthropic"] = saved
        self.assertIn("pip install anthropic", str(ctx.exception))

    def test_repr_hides_the_key(self):
        self.assertNotIn(KEY, repr(self.provider(None)))


try:
    import anthropic as real_sdk
except ImportError:
    real_sdk = None


@unittest.skipIf(real_sdk is None, "the anthropic SDK is not installed")
class RealSdkSurfaceTest(unittest.TestCase):
    """The names and shapes the adapter relies on exist in the installed SDK (no network, no key)."""

    def test_exception_names_and_hierarchy_match_the_stand_in(self):
        for name in ("APIConnectionError", "APITimeoutError", "APIStatusError", "AuthenticationError",
                     "PermissionDeniedError", "RateLimitError"):
            self.assertTrue(hasattr(real_sdk, name), name)
        self.assertTrue(issubclass(real_sdk.APITimeoutError, real_sdk.APIConnectionError))
        for name in ("AuthenticationError", "PermissionDeniedError", "RateLimitError"):
            self.assertTrue(issubclass(getattr(real_sdk, name), real_sdk.APIStatusError))
        self.assertFalse(issubclass(real_sdk.APIStatusError, real_sdk.APIConnectionError))

    def test_beta_create_accepts_the_parameters_we_send(self):
        import inspect
        client = real_sdk.Anthropic(api_key="not-a-real-key")
        params = inspect.signature(client.beta.messages.create).parameters
        for name in ("model", "max_tokens", "system", "messages", "output_config", "betas", "fallbacks"):
            self.assertIn(name, params)
        plain = inspect.signature(client.messages.create).parameters
        for name in ("model", "max_tokens", "system", "messages", "output_config"):
            self.assertIn(name, plain)


class SettingsTest(unittest.TestCase):
    def env_file(self, content, mode=0o600):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        path = os.path.join(d.name, ".env")
        with open(path, "w") as f:
            f.write(content)
        os.chmod(path, mode)
        return path

    def test_defaults_to_no_fallback_and_missing_file_is_fine(self):
        s = Settings(environ={}, env_file="/nonexistent/.env")
        self.assertEqual(s.fallback, "none")
        self.assertIsNone(make_provider(s))

    def test_reads_the_file_and_the_environment_wins(self):
        path = self.env_file('# comment\nZASTOR_FALLBACK=gemini\nGEMINI_API_KEY="from-file"\nZASTOR_GEMINI_MODEL=m1\n')
        s = Settings(environ={"GEMINI_API_KEY": "from-env"}, env_file=path)
        self.assertEqual((s.fallback, s.gemini_key, s.gemini_model), ("gemini", "from-env", "m1"))

    def test_repr_never_shows_a_key(self):
        s = Settings(environ={"ZASTOR_FALLBACK": "anthropic", "ANTHROPIC_API_KEY": KEY, "GEMINI_API_KEY": KEY},
                     env_file="/nonexistent")
        self.assertNotIn(KEY, repr(s))
        self.assertNotIn(KEY, str(vars(make_provider(s)).get("model")))

    def test_unknown_fallback_is_refused(self):
        with self.assertRaises(ValueError):
            Settings(environ={"ZASTOR_FALLBACK": "openai"}, env_file="/nonexistent")

    @unittest.skipUnless(os.name == "posix", "file modes are POSIX")
    def test_warns_when_the_env_file_is_readable_by_others(self):
        open_file = self.env_file("ZASTOR_FALLBACK=none\n", mode=0o644)
        private_file = self.env_file("ZASTOR_FALLBACK=none\n", mode=0o600)
        self.assertTrue(Settings(environ={}, env_file=open_file).warnings)
        self.assertFalse(Settings(environ={}, env_file=private_file).warnings)

    def test_make_provider_needs_the_key_for_gemini(self):
        with self.assertRaises(ValueError):
            make_provider(Settings(environ={"ZASTOR_FALLBACK": "gemini"}, env_file="/nonexistent"))
        p = make_provider(Settings(environ={"ZASTOR_FALLBACK": "gemini", "GEMINI_API_KEY": KEY}, env_file="/nonexistent"))
        self.assertEqual(p.name, "gemini")
        p = make_provider(Settings(environ={"ZASTOR_FALLBACK": "anthropic"}, env_file="/nonexistent"))
        self.assertEqual((p.name, p.model), ("anthropic", "claude-opus-5-5"))

    def test_read_env_file_ignores_junk_lines(self):
        path = self.env_file("\n# x\nnot a pair\nA=1\n B = two \n")
        self.assertEqual(read_env_file(path), {"A": "1", "B": "two"})


if __name__ == "__main__":
    unittest.main()
