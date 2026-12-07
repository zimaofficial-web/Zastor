import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import torch
except ImportError:          # CI without PyTorch still runs the other tests
    torch = None

from zastor.tokenizer import Tokenizer  # noqa: E402

FIXTURE = os.path.join(ROOT, "tests", "fixtures", "smoke_corpus.txt")


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from zastor.model import GRUConfig, GRULM
        from zastor import train as T
        cls.GRUConfig, cls.GRULM, cls.T = GRUConfig, GRULM, T
        with open(FIXTURE, encoding="utf-8") as f:
            text = f.read()
        cls.tok = Tokenizer.train([text], vocab_size=300)
        ids = torch.tensor(cls.tok.encode(text), dtype=torch.long)
        cls.train_ids = ids.repeat(6)             # tiny fixture: repeat it so there are enough windows
        cls.val_ids = ids.repeat(3)

    def small_model(self):
        torch.manual_seed(0)
        return self.GRULM(self.GRUConfig(vocab_size=self.tok.vocab_size, d_model=48, n_layers=2, dropout=0.0))

    def cfg(self, **kw):
        base = dict(steps=60, batch_size=8, block_size=32, lr=5e-3, warmup_steps=5, eval_every=30,
                    eval_batches=2, checkpoint_every=1000, seed=7)
        base.update(kw)
        return self.T.TrainConfig(**base)

    def test_forward_shapes_and_initial_loss(self):
        m = self.small_model()
        x = torch.randint(0, m.config.vocab_size, (3, 10))
        logits, hidden, loss = m(x, targets=x)
        self.assertEqual(tuple(logits.shape), (3, 10, m.config.vocab_size))
        self.assertEqual(tuple(hidden.shape), (2, 3, 48))
        import math
        self.assertAlmostEqual(float(loss), math.log(m.config.vocab_size), delta=0.7)   # about uniform at start

    def test_tied_embeddings_counted_once(self):
        tied = self.small_model()
        untied = self.GRULM(self.GRUConfig(vocab_size=self.tok.vocab_size, d_model=48, tie_embeddings=False))
        self.assertEqual(untied.num_parameters() - tied.num_parameters(), self.tok.vocab_size * 48)

    def test_training_lowers_the_loss(self):
        m = self.small_model()
        before = self.T.evaluate(m, self.val_ids, self.cfg(), "cpu")
        result = self.T.train(m, self.train_ids, self.val_ids, self.cfg(), device="cpu", log=lambda s: None)
        self.assertLess(result["val_loss"], before - 1.0)

    def test_resume_equals_straight_run(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "run.pt")
            straight = self.small_model()
            self.T.train(straight, self.train_ids, self.val_ids, self.cfg(steps=20), device="cpu", log=lambda s: None)
            first = self.small_model()
            self.T.train(first, self.train_ids, self.val_ids, self.cfg(steps=20), checkpoint=path, device="cpu",
                         log=lambda s: None, until=10)
            resumed = self.small_model()           # a fresh process would start like this, then load the file
            self.T.train(resumed, self.train_ids, self.val_ids, self.cfg(steps=20), checkpoint=path,
                         device="cpu", log=lambda s: None)
        for a, b in zip(straight.parameters(), resumed.parameters()):
            self.assertTrue(torch.allclose(a, b, atol=1e-6))

    def test_checkpoint_loads_without_executing_code(self):
        m = self.small_model()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "run.pt")
            self.T.train(m, self.train_ids, self.val_ids, self.cfg(steps=5), checkpoint=path, device="cpu",
                         log=lambda s: None)
            loaded = self.T.load_model(path)
            x = torch.randint(0, m.config.vocab_size, (1, 8))
            m.eval()
            self.assertTrue(torch.allclose(m(x)[0], loaded(x)[0], atol=1e-6))

    def test_time_limit_stops_and_saves(self):
        m = self.small_model()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "run.pt")
            r = self.T.train(m, self.train_ids, self.val_ids, self.cfg(steps=100000, max_seconds=0.5),
                             checkpoint=path, device="cpu", log=lambda s: None)
            self.assertLess(r["step"], 100000)
            self.assertEqual(self.T.load_checkpoint(path)["step"], r["step"])

    def test_generation_uses_state_and_is_valid(self):
        m = self.small_model()
        self.T.train(m, self.train_ids, self.val_ids, self.cfg(steps=80), device="cpu", log=lambda s: None)
        prompt = self.tok.encode("Set a timer")
        g = torch.Generator().manual_seed(1)
        out = m.generate(prompt, 30, temperature=0.7, generator=g)
        self.assertEqual(len(out), 30)
        self.assertTrue(all(0 <= i < self.tok.vocab_size for i in out))
        self.assertIsInstance(self.tok.decode(out), str)
        # greedy decoding is deterministic, and equals feeding the whole text again (the state is correct)
        a = m.generate(prompt, 12, temperature=0)
        b = m.generate(prompt, 12, temperature=0)
        self.assertEqual(a, b)
        full = torch.tensor([prompt + a[:-1]])
        m.eval()
        logits = m(full)[0][0, len(prompt) - 1:]
        self.assertEqual(logits.argmax(-1).tolist(), a)

    def test_generation_rejects_empty_prompt(self):
        with self.assertRaises(ValueError):
            self.small_model().generate([], 5)

    def test_learning_rate_schedule(self):
        cfg = self.cfg(steps=100, warmup_steps=10, lr=1.0, min_lr_ratio=0.1)
        self.assertLess(self.T.lr_at(0, cfg), self.T.lr_at(9, cfg))
        self.assertAlmostEqual(self.T.lr_at(10, cfg), 1.0, places=5)
        self.assertAlmostEqual(self.T.lr_at(100, cfg), 0.1, places=5)


if __name__ == "__main__":
    unittest.main()
