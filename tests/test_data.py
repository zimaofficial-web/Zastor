import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zastor.data import Corpus, doc_id, is_heldout  # noqa: E402

GOOD = "Zima is a personal assistant that helps with everyday tasks."


def fake_google_key():
    return "AI" + "za" + "A" * 35          # built at runtime so this file holds no key-shaped text


class CorpusTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.corpus = Corpus(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def test_adds_open_document_with_licence(self):
        self.assertEqual(self.corpus.add(GOOD, source="wiki-en", license="CC-BY-SA-4.0", lang="en"), "added")
        (record,) = list(self.corpus.documents())
        self.assertEqual((record["license"], record["source"], record["lang"]), ("cc-by-sa-4.0", "wiki-en", "en"))

    def test_refuses_unknown_licence(self):
        self.assertEqual(self.corpus.add(GOOD, source="x", license="all-rights-reserved", lang="en"), "unknown_license")
        self.assertEqual(self.corpus.add(GOOD, source="x", license="", lang="en"), "unknown_license")

    def test_private_never_enters_open_corpus(self):
        self.assertEqual(self.corpus.add(GOOD, source="notes", license="private", lang="en"), "private_in_open_corpus")
        self.assertEqual(list(self.corpus.documents()), [])

    def test_private_goes_to_its_own_folder(self):
        self.assertEqual(self.corpus.add(GOOD, source="notes", license="private", lang="en", private=True), "added")
        self.assertEqual(list(self.corpus.documents(private=False)), [])
        self.assertEqual(len(list(self.corpus.documents(private=True))), 1)
        self.assertTrue(os.path.exists(os.path.join(self.dir.name, "private", "docs.jsonl")))

    def test_private_needs_private_licence(self):
        self.assertEqual(self.corpus.add(GOOD, source="n", license="mit", lang="en", private=True),
                         "private_needs_private_license")

    def test_same_text_cannot_be_in_both_corpora(self):
        self.corpus.add(GOOD, source="n", license="private", lang="en", private=True)
        self.assertEqual(self.corpus.add(GOOD, source="w", license="mit", lang="en"), "duplicate")

    def test_duplicates_dropped_even_after_reopening(self):
        self.corpus.add(GOOD, source="w", license="mit", lang="en")
        self.assertEqual(self.corpus.add("  " + GOOD + "\r\n", source="w", license="mit", lang="en"), "duplicate")
        reopened = Corpus(self.dir.name)
        self.assertEqual(reopened.add(GOOD, source="w", license="mit", lang="en"), "duplicate")

    def test_refuses_text_with_a_credential(self):
        text = "Use this key for the service: " + fake_google_key()
        self.assertEqual(self.corpus.add(text, source="w", license="mit", lang="en"), "contains_secret")
        self.assertEqual(self.corpus.add(text, source="n", license="private", lang="en", private=True),
                         "contains_secret")

    def test_language_and_length(self):
        self.assertEqual(self.corpus.add(GOOD, source="w", license="mit", lang="de"), "unsupported_language")
        self.assertEqual(self.corpus.add("short", source="w", license="mit", lang="en"), "too_short")

    def test_normalises_unicode(self):
        decomposed = "Café au lait est une boisson populaire en France."
        self.corpus.add(decomposed, source="w", license="mit", lang="fr")
        (record,) = list(self.corpus.documents())
        self.assertIn("Café", record["text"])

    def test_report_counts_and_flags_share_alike(self):
        self.corpus.add(GOOD, source="a", license="cc-by-sa-4.0", lang="en")
        self.corpus.add(GOOD + " Bonjour le monde entier.", source="b", license="mit", lang="fr")
        report = self.corpus.report()
        self.assertEqual(report["documents"], 2)
        self.assertEqual(report["share_alike_documents"], 1)
        self.assertEqual(report["by_language"], {"en": 1, "fr": 1})

    def test_held_out_split_is_stable_and_about_the_right_size(self):
        ids = [doc_id(f"document number {i} with some text") for i in range(2000)]
        flags = [is_heldout(i, 5) for i in ids]
        self.assertEqual(flags, [is_heldout(i, 5) for i in ids])           # the same every time
        self.assertTrue(80 < sum(flags) < 125, sum(flags))                  # about 5% of 2000
        self.assertFalse(any(is_heldout(i, 0) for i in ids))
        self.assertTrue(all(is_heldout(i, 100) for i in ids))


if __name__ == "__main__":
    unittest.main()
