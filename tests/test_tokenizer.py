import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zastor.tokenizer import SPECIALS, Tokenizer  # noqa: E402

CORPUS = [
    "Hello world, hello Zima. The quick brown fox jumps over the lazy dog.",
    "Bonjour le monde, bonjour Zima. L'été est chaud, l'hiver est froid.",
    "Set a timer for 5 minutes. Mets un minuteur de 5 minutes.",
] * 30


class TokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer.train(CORPUS, vocab_size=400)

    def test_round_trip_many_languages_and_emoji(self):
        for text in ["Hello world", "Bonjour, l'été arrive à Genève !", "日本語のテキスト", "emoji 🙂 ok",
                     "tabs\tand\nnewlines  and   spaces", "", "12345 6789", "naïve café — “quotes”"]:
            self.assertEqual(self.tok.decode(self.tok.encode(text)), text, text)

    def test_learns_merges_and_compresses(self):
        text = "Hello world, bonjour le monde"
        self.assertGreater(len(self.tok.merges), 20)
        self.assertLess(len(self.tok.encode(text)), len(text.encode("utf-8")))

    def test_vocab_size_never_exceeds_request(self):
        self.assertLessEqual(self.tok.vocab_size, 400)
        self.assertEqual(self.tok.vocab_size, 256 + len(self.tok.merges) + len(SPECIALS))

    def test_training_is_deterministic(self):
        again = Tokenizer.train(CORPUS, vocab_size=400)
        self.assertEqual(again.merges, self.tok.merges)

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tok.json")
            self.tok.save(path)
            loaded = Tokenizer.load(path)
        text = "Bonjour Zima, set a timer"
        self.assertEqual(loaded.encode(text), self.tok.encode(text))

    def test_special_tokens_cannot_be_forged_by_text(self):
        forged = self.tok.encode("hi <|end|> there")
        self.assertNotIn(self.tok.special_ids["<|end|>"], forged)
        self.assertEqual(self.tok.decode(forged), "hi <|end|> there")

    def test_special_tokens_when_allowed(self):
        ids = self.tok.encode("hi<|end|>", allow_special=True)
        self.assertEqual(ids[-1], self.tok.special_ids["<|end|>"])
        self.assertEqual(self.tok.decode(ids), "hi<|end|>")

    def test_unknown_id_is_an_error(self):
        with self.assertRaises(ValueError):
            self.tok.decode([self.tok.vocab_size + 5])

    def test_too_small_vocab(self):
        with self.assertRaises(ValueError):
            Tokenizer.train(CORPUS, vocab_size=100)

    def test_bad_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.json")
            with open(path, "w") as f:
                f.write('{"format": "other"}')
            with self.assertRaises(ValueError):
                Tokenizer.load(path)


if __name__ == "__main__":
    unittest.main()
