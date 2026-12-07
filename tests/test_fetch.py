import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import fetch_wikipedia as fw  # noqa: E402
from zastor.data import Corpus  # noqa: E402


def page(title, text):
    return {"title": title, "extract": text}


LONG = "Paris is the capital and most populous city of France. " * 6


def answer(*pages):
    return {"query": {"pages": list(pages)}}


class FetchTest(unittest.TestCase):
    def test_keeps_real_articles_and_drops_short_and_disambiguation(self):
        payload = answer(page("Paris", LONG), page("Tiny", "too short"),
                         page("Mercury", "Mercury may refer to: " + "x " * 200), page("Empty", None))
        self.assertEqual([t for t, _ in fw.parse_pages(payload)], ["Paris"])

    def test_answer_without_pages_is_fine(self):
        self.assertEqual(list(fw.parse_pages({})), [])
        self.assertEqual(list(fw.parse_pages({"query": {}})), [])

    def test_fetch_stores_with_licence_and_source_and_skips_duplicates(self):
        calls = []

        def fake_get(url):
            calls.append(url)
            return answer(page("Paris", LONG), page("Lyon", LONG.replace("Paris", "Lyon")))

        with tempfile.TemporaryDirectory() as d:
            corpus = Corpus(d)
            added = fw.fetch(corpus, "en", 2, get=fake_get, pause=0, log=lambda s: None)
            self.assertEqual(added, 2)
            docs = list(corpus.documents())
        self.assertEqual({(r["source"], r["license"], r["lang"]) for r in docs},
                         {("wikipedia-en", "cc-by-sa-4.0", "en")})
        self.assertIn("en.wikipedia.org", calls[0])

    def test_waits_and_retries_when_the_api_reports_an_error(self):
        answers = [{"error": {"code": "maxlag"}}, answer(page("Paris", LONG))]
        sleeps = []
        with tempfile.TemporaryDirectory() as d:
            n = fw.fetch(Corpus(d), "fr", 1, get=lambda url: answers.pop(0), pause=0, log=lambda s: None,
                         sleep=sleeps.append)
        self.assertEqual(n, 1)
        self.assertGreaterEqual(sleeps[0], 5)

    def test_url_asks_for_intro_text_only(self):
        url = fw.api_url("fr")
        self.assertTrue(url.startswith("https://fr.wikipedia.org/w/api.php?"))
        self.assertIn("exintro=1", url)
        self.assertIn("grnnamespace=0", url)


if __name__ == "__main__":
    unittest.main()
