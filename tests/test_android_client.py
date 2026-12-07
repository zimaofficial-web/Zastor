"""The Kotlin client cannot be compiled here, so these tests check what can be checked: that every field it
reads exists in what the real API returns, and that its source keeps the rules (loopback only, no skip-the-screen
intents, no hard-coded secrets)."""
import os
import re
import unittest

from zastor.assistant import Answer
from zastor.server import ZimaAPI

DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "clients", "android")


def read(name):
    with open(os.path.join(DIR, name), encoding="utf-8") as f:
        return f.read()


class Fake:
    def ask(self, q, **kw):
        return Answer("x", "zastor", "ok", 0.9, [{"n": 1, "title": "t", "source": "s", "license": "l"}])


def keys(obj):
    out = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(k); out |= keys(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= keys(v)
    return out


class AndroidClientTests(unittest.TestCase):
    def test_fields_the_client_reads_exist_in_the_api(self):
        api = ZimaAPI(Fake())
        have = keys(api.ask({"question": "q"})[1]) | keys(api.action({"text": "/call 0612345678"})[1])
        used = set(re.findall(r'(?:optString|optBoolean|optInt|getString|optJSONArray|getJSONObject)\("(\w+)"',
                              read("ZastorClient.kt")))
        used -= {"error"}   # only read from error responses
        self.assertEqual(used - have, set())

    def test_request_fields_the_client_sends_are_the_ones_the_api_reads(self):
        sent = set(re.findall(r'\.put\("(\w+)"', read("ZastorClient.kt")))
        self.assertEqual(sent, {"question", "allow_fallback", "text"})

    def test_only_loopback_and_no_redirects(self):
        src = read("ZastorClient.kt")
        self.assertEqual(re.findall(r'URL\("([^"$]*)', src), ["http://127.0.0.1:"])
        self.assertNotIn("https://", src)
        self.assertIn("instanceFollowRedirects = false", src)

    def test_intents_open_screens_only(self):
        src = read("ProposalIntents.kt")
        code = "\n".join(l for l in src.splitlines() if not l.strip().startswith(("*", "/*", "//")))
        for banned in ("ACTION_CALL", "SKIP_UI", "sendTextMessage", "SmsManager", "startActivity"):
            self.assertNotIn(banned, code)
        self.assertEqual(sorted(set(re.findall(r'^\s*"(\w+)" ->', code, re.M))), ["https", "mailto", "sms", "tel"])

    def test_no_secrets_in_the_client_files(self):
        from zastor.secrets import find_secrets
        for n in ("ZastorClient.kt", "ProposalIntents.kt", "README.md"):
            self.assertFalse(find_secrets(read(n)), n)


if __name__ == "__main__":
    unittest.main()
