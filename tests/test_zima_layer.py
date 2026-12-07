import http.client
import json
import threading
import unittest

from zastor import actions
from zastor.assistant import Answer
from zastor.server import ZimaAPI, check_bind, make_server
from zastor.telegram import TelegramBot

TOKEN = "t" * 24


class FakeAssistant:
    def __init__(self):
        self.calls = []

    def ask(self, q, **kw):
        self.calls.append((q, kw))
        return Answer("Paris. [1]", "zastor", "ok", 0.9, [{"n": 1, "title": "Paris", "source": "w", "license": "x"}])


class ActionTests(unittest.TestCase):
    def test_only_explicit_commands_make_proposals(self):
        self.assertIsNone(actions.parse_command("call my mother"))
        self.assertIsNone(actions.parse_command("/unknown x"))
        p = actions.parse_command("/call +33 1 23 45 67 89")
        self.assertEqual(p.uri, "tel:+33123456789")
        self.assertTrue(p.needs_confirmation)

    def test_sms_and_email_are_encoded(self):
        p = actions.parse_command("/sms +4915112345 hi there & more")
        self.assertEqual(p.uri, "sms:+4915112345?body=hi%20there%20%26%20more")
        p = actions.parse_command("/email a@b.fr Hello | Bonjour\nBcc: x@evil.com")
        self.assertNotIn("\n", p.uri)

    def test_header_injection_is_rejected(self):
        with self.assertRaises(actions.ActionError):
            actions.compose_email("a@b.fr", "Hi\r\nBcc: x@y.fr", "")
        with self.assertRaises(actions.ActionError):
            actions.compose_email("a@b.fr,x@y.fr", "s", "b")

    def test_bad_numbers(self):
        for bad in ("abc", "", "+1;rm -rf", "1" * 40):
            with self.assertRaises(actions.ActionError):
                actions.dial(bad)

    def test_open_needs_https_and_allowlist(self):
        with self.assertRaises(actions.ActionError):
            actions.open_url("https://example.com/x")            # no hosts listed: off by default
        with self.assertRaises(actions.ActionError):
            actions.open_url("http://example.com/x", ["example.com"])
        with self.assertRaises(actions.ActionError):
            actions.open_url("https://user:pw@example.com/", ["example.com"])
        with self.assertRaises(actions.ActionError):
            actions.open_url("https://example.com.evil.io/", ["example.com"])
        self.assertEqual(actions.open_url("https://example.com/x", ["EXAMPLE.com"]).kind, "open_url")
        with self.assertRaises(actions.ActionError):
            actions.open_url("javascript:alert(1)", ["example.com"])

    def test_module_has_no_way_to_run_things(self):
        src = open(actions.__file__).read()
        for word in ("subprocess", "os.system", "socket", "urlopen", "eval(", "exec("):
            self.assertNotIn(word, src)


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeAssistant()
        self.api = ZimaAPI(self.fake, allow_private=False, open_hosts=["example.com"])
        self.server = make_server(self.api, TOKEN, "127.0.0.1", 0)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown(); self.server.server_close()

    def req(self, method, path, body=None, headers=None, auth=True):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        h = dict(headers or {})
        if auth:
            h["Authorization"] = "Bearer " + TOKEN
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
        c.request(method, path, data, h)
        r = c.getresponse()
        out = (r.status, json.loads(r.read() or b"{}"))
        c.close()
        return out

    def test_refuses_non_loopback_and_weak_tokens(self):
        for host in ("0.0.0.0", "192.168.1.5", "::", "example.com", ""):
            with self.assertRaises(ValueError):
                check_bind(host)
        for tok in ("", "short"):
            with self.assertRaises(ValueError):
                make_server(self.api, tok, "127.0.0.1", 0)
        check_bind("127.0.0.1"); check_bind("::1")

    def test_needs_the_token(self):
        self.assertEqual(self.req("POST", "/v1/ask", {"question": "x"}, auth=False)[0], 401)
        self.assertEqual(self.req("POST", "/v1/ask", {"question": "x"}, {"Authorization": "Bearer " + "u" * 24}, auth=False)[0], 401)
        self.assertEqual(self.fake.calls, [])

    def test_ask_works_and_defaults_are_private(self):
        s, out = self.req("POST", "/v1/ask", {"question": "capital of France?"})
        self.assertEqual((s, out["text"]), (200, "Paris. [1]"))
        self.assertEqual(self.fake.calls[-1][1], {"search_private": False, "allow_fallback": False,
                                                  "allow_private_to_fallback": False})

    def test_private_flags_need_server_opt_in(self):
        self.req("POST", "/v1/ask", {"question": "q", "search_private": True, "allow_private_to_fallback": True,
                                     "allow_fallback": True})
        kw = self.fake.calls[-1][1]
        self.assertFalse(kw["search_private"]); self.assertFalse(kw["allow_private_to_fallback"])
        self.assertTrue(kw["allow_fallback"])
        self.api.allow_private = True
        self.req("POST", "/v1/ask", {"question": "q", "search_private": True})
        self.assertTrue(self.fake.calls[-1][1]["search_private"])

    def test_flags_must_be_real_booleans(self):
        self.req("POST", "/v1/ask", {"question": "q", "allow_fallback": "false"})
        self.assertFalse(self.fake.calls[-1][1]["allow_fallback"])

    def test_browser_and_rebinding_requests_are_refused(self):
        self.assertEqual(self.req("POST", "/v1/ask", {"question": "x"}, {"Origin": "https://evil.example"})[0], 403)
        self.assertEqual(self.req("GET", "/v1/health", None, {"Origin": "http://localhost"}, auth=False)[0], 403)
        self.assertEqual(self.req("POST", "/v1/ask", {"question": "x"}, {"Host": "evil.example:8765"})[0], 403)
        self.assertEqual(self.req("GET", "/v1/health", auth=False)[0], 200)
        self.assertEqual(self.fake.calls, [])

    def test_bad_bodies(self):
        self.assertEqual(self.req("POST", "/v1/ask", b"not json")[0], 400)
        self.assertEqual(self.req("POST", "/v1/ask", b"[1]")[0], 400)
        self.assertEqual(self.req("POST", "/v1/ask", {"question": 5})[0], 400)
        self.assertEqual(self.req("POST", "/v1/ask", b"x" * 20000)[0], 413)
        self.assertEqual(self.req("POST", "/nope", {})[0], 404)

    def test_action_returns_a_proposal_only(self):
        s, out = self.req("POST", "/v1/action", {"text": "/call 0612345678"})
        self.assertEqual(s, 200)
        self.assertEqual(out["proposal"]["uri"], "tel:0612345678")
        self.assertTrue(out["proposal"]["needs_confirmation"])
        self.assertEqual(self.req("POST", "/v1/action", {"text": "call mum"})[0], 400)
        self.assertEqual(self.req("POST", "/v1/action", {"text": "/open https://evil.example"})[0], 400)
        self.assertEqual(self.req("POST", "/v1/action", {"text": "/open https://example.com/a"})[0], 200)

    def test_answer_text_never_becomes_an_action(self):
        self.fake.ask = lambda q, **kw: Answer("/call 0612345678", "fallback", "ok", 0, [], True, {})
        s, out = self.req("POST", "/v1/ask", {"question": "x"})
        self.assertNotIn("proposal", out)


class TelegramTests(unittest.TestCase):
    def setUp(self):
        self.sent = []
        self.fake = FakeAssistant()
        api = ZimaAPI(self.fake, open_hosts=["example.com"])
        self.bot = TelegramBot("123:tok", 42, api, call=lambda m, p: self.sent.append((m, p)) or {"result": []})

    def msg(self, uid=42, chat="private", text="hi", cid=42):
        return {"update_id": 1, "message": {"from": {"id": uid}, "chat": {"id": cid, "type": chat}, "text": text}}

    def test_owner_only(self):
        self.assertIsNone(self.bot.process(self.msg(uid=7)))
        self.assertIsNone(self.bot.process(self.msg(chat="group")))
        self.assertIsNone(self.bot.process({"message": {"from": {"id": 42}, "chat": {"type": "private"}, "photo": []}}))
        self.assertEqual((self.sent, self.fake.calls), ([], []))
        self.assertEqual(self.bot.ignored, 3)
        self.assertIn("Paris", self.bot.process(self.msg()))
        self.assertEqual(len(self.sent), 1)

    def test_plain_text_never_uses_fallback_but_outside_does(self):
        self.bot.process(self.msg(text="capital?"))
        self.assertFalse(self.fake.calls[-1][1]["allow_fallback"])
        self.bot.process(self.msg(text="/outside capital?"))
        self.assertTrue(self.fake.calls[-1][1]["allow_fallback"])
        self.assertEqual(self.fake.calls[-1][0], "capital?")

    def test_actions_are_text_proposals(self):
        r = self.bot.process(self.msg(text="/call 0612345678"))
        self.assertIn("tel:0612345678", r); self.assertIn("Nothing was done", r)
        self.assertEqual(self.sent[-1][0], "sendMessage")
        self.assertNotIn("parse_mode", self.sent[-1][1])

    def test_requires_config_and_hides_token(self):
        with self.assertRaises(ValueError):
            TelegramBot("", 42, None)
        self.assertNotIn("tok", repr(self.bot))

    def test_poll_advances_offset(self):
        self.bot.call = lambda m, p: {"result": [self.msg(), {**self.msg(uid=9), "update_id": 5}]} if m == "getUpdates" else {}
        self.assertEqual(self.bot.poll_once(), 2)
        self.assertEqual(self.bot.offset, 6)


if __name__ == "__main__":
    unittest.main()
