import math
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import torch
except ImportError:
    torch = None

from zastor.tokenizer import Tokenizer  # noqa: E402

FIXTURE = os.path.join(ROOT, "tests", "fixtures", "smoke_corpus.txt")


@unittest.skipIf(torch is None, "PyTorch is not installed")
class MoETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from zastor import moe, train as T, evaluate, factory
        from zastor.model import GRUConfig, GRULM
        cls.moe, cls.T, cls.evaluate, cls.factory = moe, T, evaluate, factory
        cls.GRUConfig, cls.GRULM = GRUConfig, GRULM
        with open(FIXTURE, encoding="utf-8") as f:
            cls.text = f.read()
        cls.tok = Tokenizer.train([cls.text], vocab_size=300)
        ids = torch.tensor(cls.tok.encode(cls.text), dtype=torch.long)
        cls.train_ids, cls.val_ids = ids.repeat(6), ids.repeat(3)

    def hybrid(self, **kw):
        base = dict(vocab_size=self.tok.vocab_size, d_model=32, n_layers=2, dropout=0.0, ffn_hidden=24,
                    n_experts=4, top_k=2)
        base.update(kw)
        torch.manual_seed(0)
        return self.moe.GRUFFNLM(self.moe.HybridConfig(**base))

    def cfg(self, **kw):
        base = dict(steps=60, batch_size=8, block_size=32, lr=5e-3, warmup_steps=5, eval_every=30,
                    eval_batches=2, checkpoint_every=1000, seed=7)
        base.update(kw)
        return self.T.TrainConfig(**base)

    # ---- configuration ----
    def test_config_validation(self):
        H = self.moe.HybridConfig
        with self.assertRaises(ValueError):
            H(vocab_size=10, n_experts=1)
        with self.assertRaises(ValueError):
            H(vocab_size=10, n_experts=4, top_k=5)
        with self.assertRaises(ValueError):
            H(vocab_size=10, n_experts=4, top_k=0)
        H(vocab_size=10, n_experts=0)           # dense is fine, top_k is then unused

    def test_dense_matching_has_the_same_compute_per_token(self):
        moe = self.hybrid()
        dense = self.moe.GRUFFNLM(self.moe.dense_matching(moe.config))
        self.assertEqual(dense.config.n_experts, 0)
        self.assertEqual(dense.config.ffn_hidden, 24 * 2)
        # per token, the MoE runs top_k experts of `ffn_hidden`: the same multiply-adds as one FFN of twice the size
        self.assertAlmostEqual(dense.active_parameters(), moe.active_parameters(), delta=0.1 * dense.num_parameters())

    # ---- routing ----
    def test_every_token_uses_exactly_top_k_experts(self):
        m = self.hybrid()
        x = torch.randint(0, m.config.vocab_size, (3, 10))
        m(x)
        for layer in m.moe_layers:
            self.assertEqual(sum(layer.counts), 3 * 10 * 2)          # tokens x top_k slots
            self.assertAlmostEqual(float(layer.load.sum()), 1.0, places=5)

    def test_one_expert_taking_everything_equals_a_dense_ffn(self):
        torch.manual_seed(1)
        layer = self.moe.MoEFFN(16, 8, n_experts=2, top_k=2)
        # top_k == n_experts with equal weights on identical experts must equal one expert's output
        layer.experts[1].load_state_dict(layer.experts[0].state_dict())
        x = torch.randn(2, 5, 16)
        self.assertTrue(torch.allclose(layer(x), layer.experts[0](x), atol=1e-5))

    def test_mixing_weights_add_up_to_one(self):
        torch.manual_seed(3)
        layer = self.moe.MoEFFN(16, 8, n_experts=4, top_k=2)
        for e in range(1, 4):                     # identical experts: whatever the router picks, the mix must equal one
            layer.experts[e].load_state_dict(layer.experts[0].state_dict())
        x = torch.randn(2, 5, 16)
        self.assertTrue(torch.allclose(layer(x), layer.experts[0](x), atol=1e-5))

    def test_unrouted_experts_get_no_gradient(self):
        torch.manual_seed(2)
        layer = self.moe.MoEFFN(8, 8, n_experts=4, top_k=1)
        with torch.no_grad():
            layer.router.weight.zero_()
            layer.router.weight[2] = 5.0                               # every positive input prefers expert 2
        x = torch.rand(2, 6, 8) + 0.5
        layer(x).sum().backward()
        self.assertEqual(layer.counts, [0, 0, 12, 0])
        for e in (0, 1, 3):
            self.assertTrue(all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in layer.experts[e].parameters()))
        self.assertGreater(float(layer.experts[2].up.weight.grad.abs().sum()), 0)

    # ---- load balancing ----
    def test_balance_loss_is_one_when_balanced_and_n_experts_when_collapsed(self):
        layer = self.moe.MoEFFN(8, 8, n_experts=4, top_k=1)
        x = torch.rand(2, 6, 8) + 0.5
        with torch.no_grad():
            layer.router.weight.zero_()
        layer(x)
        self.assertAlmostEqual(float(layer.aux), 1.0, places=4)         # uniform probabilities
        with torch.no_grad():
            layer.router.weight[0] = 50.0
        layer(x)
        self.assertAlmostEqual(float(layer.aux), 4.0, places=2)         # everything on one expert

    def test_balance_loss_reaches_the_router(self):
        m = self.hybrid()
        x = torch.randint(0, m.config.vocab_size, (2, 12))
        m(x)
        m.last_aux.backward()
        self.assertGreater(float(m.moe_layers[0].router.weight.grad.abs().sum()), 0)

    # ---- the model ----
    def test_forward_shapes_and_initial_loss(self):
        for n_experts in (0, 4):
            m = self.hybrid(n_experts=n_experts)
            x = torch.randint(0, m.config.vocab_size, (3, 10))
            logits, hidden, loss = m(x, targets=x)
            self.assertEqual(tuple(logits.shape), (3, 10, m.config.vocab_size))
            self.assertEqual(len(hidden), 2)
            self.assertAlmostEqual(float(loss), math.log(m.config.vocab_size), delta=0.8)

    def test_moe_has_more_parameters_than_it_uses(self):
        m = self.hybrid()
        self.assertLess(m.active_parameters(), m.num_parameters())
        dense = self.hybrid(n_experts=0)
        self.assertEqual(dense.active_parameters(), dense.num_parameters())
        self.assertIsNone(dense.expert_loads())

    def test_moe_training_lowers_the_loss_and_keeps_experts_in_use(self):
        m = self.hybrid()
        before = self.T.evaluate(m, self.val_ids, self.cfg(), "cpu")
        r = self.T.train(m, self.train_ids, self.val_ids, self.cfg(steps=80), device="cpu", log=lambda s: None)
        self.assertLess(r["val_loss"], before - 1.0)
        for share in m.expert_loads():
            self.assertGreater(float(share.min()), 0.02)                 # no expert has died

    def test_reported_loss_is_cross_entropy_without_the_balance_term(self):
        m = self.hybrid()
        m.eval()
        x = torch.randint(0, m.config.vocab_size, (2, 9))
        _, _, loss = m(x, targets=x)
        logits = m(x)[0]
        expected = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1))
        self.assertAlmostEqual(float(loss), float(expected), places=5)

    def test_generation_state_is_correct(self):
        m = self.hybrid()
        self.T.train(m, self.train_ids, self.val_ids, self.cfg(steps=60), device="cpu", log=lambda s: None)
        prompt = self.tok.encode("Set a timer")
        a = m.generate(prompt, 10, temperature=0)
        self.assertEqual(a, m.generate(prompt, 10, temperature=0))
        m.eval()
        logits = m(torch.tensor([prompt + a[:-1]]))[0][0, len(prompt) - 1:]
        self.assertEqual(logits.argmax(-1).tolist(), a)

    def test_resume_equals_straight_run_for_moe(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "run.pt")
            straight = self.hybrid()
            self.T.train(straight, self.train_ids, self.val_ids, self.cfg(steps=16), device="cpu", log=lambda s: None)
            first = self.hybrid()
            self.T.train(first, self.train_ids, self.val_ids, self.cfg(steps=16), checkpoint=path, device="cpu",
                         log=lambda s: None, until=8)
            resumed = self.hybrid()
            self.T.train(resumed, self.train_ids, self.val_ids, self.cfg(steps=16), checkpoint=path, device="cpu",
                         log=lambda s: None)
        for a, b in zip(straight.parameters(), resumed.parameters()):
            self.assertTrue(torch.allclose(a, b, atol=1e-5))

    # ---- loading ----
    def test_checkpoint_round_trip_picks_the_right_architecture(self):
        for model in (self.hybrid(), self.hybrid(n_experts=0),
                      self.GRULM(self.GRUConfig(vocab_size=self.tok.vocab_size, d_model=32))):
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "run.pt")
                self.T.train(model, self.train_ids, self.val_ids, self.cfg(steps=3), checkpoint=path, device="cpu",
                             log=lambda s: None)
                loaded = self.T.load_model(path)
            self.assertIs(type(loaded), type(model))
            x = torch.randint(0, self.tok.vocab_size, (1, 8))
            model.eval()
            self.assertTrue(torch.allclose(model(x)[0], loaded(x)[0], atol=1e-5))

    def test_old_gru_checkpoints_without_arch_still_load(self):
        old = {"vocab_size": 300, "d_model": 16, "n_layers": 1, "dropout": 0.0, "tie_embeddings": True}
        self.assertIsInstance(self.factory.build_model(old), self.GRULM)
        with self.assertRaises(ValueError):
            self.factory.build_model({**old, "arch": "transformer"})

    # ---- evaluation ----
    def test_evaluation_is_per_language_and_independent_of_batching(self):
        m = self.hybrid()
        docs = {"en": ["Zima is a personal assistant that helps with everyday tasks."] * 6,
                "fr": ["Zima est un assistant personnel qui aide au quotidien."] * 6}
        a = self.evaluate.evaluate_languages(m, self.tok, docs, block=16, batch=1)
        b = self.evaluate.evaluate_languages(m, self.tok, docs, block=16, batch=8)
        self.assertEqual(set(a), {"en", "fr", "all"})
        for lang in a:
            self.assertAlmostEqual(a[lang]["bits_per_byte"], b[lang]["bits_per_byte"], places=4)
            self.assertGreater(a[lang]["bytes"], 0)

    def test_untrained_model_scores_near_chance_and_training_improves_it(self):
        m = self.hybrid()
        docs = {"mixed": [line for line in self.text.splitlines() if line.strip()]}
        before = self.evaluate.evaluate_languages(m, self.tok, docs, block=16)["mixed"]["bits_per_byte"]
        # chance: log2(vocab) bits per token; with ~3 bytes per token that is a few bits per byte
        self.assertGreater(before, 1.5)
        self.T.train(m, self.train_ids, self.val_ids, self.cfg(steps=120), device="cpu", log=lambda s: None)
        after = self.evaluate.evaluate_languages(m, self.tok, docs, block=16)["mixed"]["bits_per_byte"]
        self.assertLess(after, before - 0.5)


if __name__ == "__main__":
    unittest.main()
