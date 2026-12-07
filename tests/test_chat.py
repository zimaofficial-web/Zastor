import threading
import unittest

from zastor.assistant import Answer
from zastor.chat import ChatError, Client, format_answer, handle, run
from zastor.server import ZimaAPI, make_server

TOKEN = "c" * 24


class Fake:
    def __init__(self):
        self.calls = []

    def ask(self, q, **kw):
        self.calls.append((q, kw))
        return Answer("Paris. [1]", "zastor", "ok", 0.9,
                      [{"n": 1, "title": "Paris", "source": "wiki", "license": "cc-by-sa-4.0"}])


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.fake = Fake()
        api = ZimaAPI(self.fake, open_hosts=["example.com"])
        self.server = make_server(api, TOKEN, "127.0.0.1", 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.client = Client(TOKEN, self.server.server_address[1])
        self.lines, self.opened = [], []

    def tearDown(self):
        self.server.shutdown(); self.server.server_close()

    def go(self, line, answer="n"):
        handle(line, self.client, self.lines.append, lambda _: answer, self.opened.append)
        return "\n".join(self.lines)

    def test_plain_question_stays_local_with_citations(self):
        out = self.go("capital of France?")
        self.assertIn("Paris. [1]", out); self.assertIn("[1] Paris (wiki, cc-by-sa-4.0)", out)
        self.assertFalse(self.fake.calls[-1][1]["allow_fallback"])

    def test_outside_allows_fallback_for_that_question_only(self):
        self.go("/outside capital?")
        self.assertTrue(self.fake.calls[-1][1]["allow_fallback"]); self.assertEqual(self.fake.calls[-1][0], "capital?")
        self.go("next")
        self.assertFalse(self.fake.calls[-1][1]["allow_fallback"])

    def test_mailto_opens_only_after_yes(self):
        self.go("/email a@b.fr Hi | Hello", "n")
        self.assertEqual(self.opened, [])
        self.go("/email a@b.fr Hi | Hello", "y")
        self.assertEqual(len(self.opened), 1); self.assertTrue(self.opened[0].startswith("mailto:"))

    def test_phone_actions_are_never_opened_here(self):
        out = self.go("/call 0612345678", "y")
        self.assertEqual(self.opened, []); self.assertIn("tel:0612345678", out); self.assertIn("phone", out)

    def test_open_needs_allowed_host(self):
        self.assertIn("allow-list", self.go("/open https://evil.example"))
        self.go("/open https://example.com/a", "y")
        self.assertEqual(self.opened, ["https://example.com/a"])

    def test_answer_text_is_never_opened(self):
        self.fake.ask = lambda q, **kw: Answer("/email a@b.fr", "fallback", "ok", 0, [], True, {})
        self.go("hello")
        self.assertEqual(self.opened, [])

    def test_errors_are_messages_not_crashes(self):
        self.assertIn("Wrong Zastor token", (lambda: (handle("x", Client("w" * 24, self.client.port), self.lines.append), "\n".join(self.lines))[1])())
        self.lines.clear()
        self.server.shutdown(); self.server.server_close()
        self.assertIn("not reachable", self.go("hi"))
        self.server = make_server(ZimaAPI(self.fake), TOKEN, "127.0.0.1", 0)  # for tearDown
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def test_loop_quits_and_needs_a_token(self):
        feed = iter(["hello", "", "/help", "/quit", "never reached"])
        out = []
        run(self.client, read=lambda _: next(feed), out=out.append)
        self.assertEqual(len(self.fake.calls), 1)
        with self.assertRaises(ChatError):
            Client("short")
        self.assertNotIn(TOKEN, repr(self.client))

    def test_format_shows_what_was_sent(self):
        s = format_answer({"text": "t", "citations": [], "source": "fallback", "confidence": 0.1, "reason": "ok",
                           "sent_to_fallback": {"provider": "gemini", "passages": 2, "private_passages": 0}})
        self.assertIn("sent to gemini", s)


if __name__ == "__main__":
    unittest.main()
