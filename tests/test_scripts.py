import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import build_index  # noqa: E402
from zastor.assistant import Assistant  # noqa: E402
from zastor.data import Corpus  # noqa: E402


class BuildIndexTest(unittest.TestCase):
    def test_title_line_becomes_the_title_and_is_not_repeated_in_the_text(self):
        self.assertEqual(build_index.split_title("Berlin\n\nBerlin is a city."), ("Berlin", "Berlin is a city."))
        self.assertEqual(build_index.split_title("No title here. Just text."), ("", "No title here. Just text."))
        self.assertEqual(build_index.split_title("One line\nsecond line\n\nbody"), ("", "One line\nsecond line\n\nbody"))

    def test_open_and_private_indexes_are_built_separately(self):
        with tempfile.TemporaryDirectory() as d:
            c = Corpus(d)
            c.add("Berlin\n\nBerlin is the capital of Germany. It is on the Spree.", source="w", license="cc0-1.0", lang="en")
            c.add("Secret\n\nThe garage code is under the blue notebook.", source="n", license="private", lang="en", private=True)
            open_index = build_index.build(c, False, 700, 120)
            private_index = build_index.build(c, True, 700, 120)
        self.assertEqual({p.source for p in open_index.passages}, {"w"})
        self.assertEqual({p.source for p in private_index.passages}, {"n"})
        self.assertTrue(all(p.private for p in private_index.passages))
        self.assertTrue(open_index.passages[0].text.startswith("Berlin is the capital"))
        self.assertEqual(open_index.passages[0].title, "Berlin")


class AnswerQualityTest(unittest.TestCase):
    def test_a_weaker_sentence_that_shares_one_word_is_not_quoted(self):
        from zastor.rag import Index
        index = Index()
        index.add_document("p", "Paris is the capital and most populous city of France.", source="w", license="mit", lang="en")
        index.add_document("b", "Berlin is the capital of Germany.", source="w", license="mit", lang="en")
        a = Assistant(index).ask("What is the capital of Germany?")
        self.assertIn("Berlin is the capital of Germany", a.text)
        self.assertNotIn("Paris", a.text)
        self.assertEqual(len(a.citations), 1)


if __name__ == "__main__":
    unittest.main()
