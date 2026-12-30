"""Small CPU regressions for the stored-state rule and the signed code range."""

import unittest
from unittest.mock import patch

import torch

from iterative_gptq import quantize
from iterative_gptq.backend import config, pack, signed_proposal
from iterative_gptq.fit import fit


class TestRefinement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        gen = torch.Generator().manual_seed(21)
        cls.w = torch.randn(64, 256, generator=gen) / 16
        cls.x = torch.randn(512, 256, generator=gen)

    def test_replay(self):
        x, w = self.x.double(), self.w
        for bits in (3, 4):
            with self.subTest(bits=bits):
                y = quantize(w, inputs=x, bits=bits)
                z = quantize(w, gram=x.T @ x / len(x), nsamples=len(x), bits=bits)
                for key in y.packed:
                    self.assertTrue(torch.equal(y.packed[key], z.packed[key]))
                for key in ("proj.g_idx", "proj.qzeros"):
                    self.assertTrue(torch.equal(y.packed[key], y.initial[key]))
                for initial, stored in ((True, y.before), (False, y.after)):
                    dense = y.dequantize(initial=initial)
                    observed = (x @ (dense.double() - w.double()).T).square().mean(0)
                    torch.testing.assert_close(observed, stored, rtol=1e-10, atol=1e-15)
                self.assertEqual(y.tried, [len(w)] + y.accepted[:-1])
                self.assertEqual(y.accepted[-1], 0)
                self.assertTrue((y.after <= y.before).all())
                self.assertLess(y.after.mean(), y.before.mean())
                self.assertEqual(y.packed["proj.scales"].dtype, torch.float16)
                if bits == 3:
                    self.assertGreater(len(y.tried), 10)

    def test_gptq_only_and_scale_only(self):
        for bits in (3, 4):
            with self.subTest(bits=bits):
                with patch("iterative_gptq.solver.refit", side_effect=AssertionError):
                    base = quantize(self.w, bits=bits, inputs=self.x, max_rounds=0)
                with patch("iterative_gptq.solver.signed_proposal", side_effect=AssertionError):
                    fit_only = quantize(self.w, bits=bits, inputs=self.x, max_rounds=1)
                self.assertEqual((base.tried, base.accepted, base.mean_attempts), ([], [], 0.0))
                self.assertTrue(torch.equal(base.before, base.after))
                self.assertTrue(torch.equal(base.after, fit_only.before))
                for key, value in base.packed.items():
                    self.assertTrue(torch.equal(value, base.initial[key]))
                    self.assertTrue(torch.equal(value, fit_only.initial[key]))
                    if key != "proj.scales":
                        self.assertTrue(torch.equal(value, fit_only.packed[key]))
                self.assertEqual(fit_only.tried, [len(self.w)])
                self.assertEqual(fit_only.mean_attempts, 1)
                self.assertGreater(fit_only.accepted[0], 0)
                self.assertTrue((fit_only.after <= base.after).all())
                self.assertLess(fit_only.after.mean(), base.after.mean())

    def test_capped_prefix_and_early_stop(self):
        complete = quantize(self.w, bits=3, inputs=self.x)
        prev = complete.before
        for limit in (1, 2, 5, len(complete.tried) + 1):
            with self.subTest(limit=limit):
                result = quantize(self.w, bits=3, inputs=self.x, max_rounds=limit)
                self.assertEqual(result.tried, complete.tried[:limit])
                self.assertEqual(result.accepted, complete.accepted[:limit])
                self.assertTrue((result.after <= prev).all())
                prev = result.after
        for key, value in complete.packed.items():
            self.assertTrue(torch.equal(value, result.packed[key]))

    def test_invalid_round_limit(self):
        for limit in (-1, False, True, 1.5, "2"):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "max_rounds"):
                quantize(self.w, bits=4, inputs=self.x, max_rounds=limit)

    def test_negative_step_and_dead_column(self):
        codes = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])
        old = torch.tensor([[1.0, 2.0]])
        gram = torch.eye(4, dtype=torch.float64)
        target = torch.tensor([[-3.0, -3.0, 0.0, 0.0]], dtype=torch.float64)
        s, _ = fit(codes, old, torch.ones(4), gram, target, 3, signed=True)
        self.assertEqual(s.tolist(), [[-3.0, 2.0]])

    def test_singular_and_bounded_fit(self):
        codes = torch.ones(1, 2, 1)
        gram = torch.ones(2, 2, dtype=torch.float64)
        s, count = fit(
            codes,
            torch.ones(1, 2),
            torch.ones(2),
            gram,
            torch.ones(1, 2, dtype=torch.float64),
            4,
            signed=True,
        )
        self.assertEqual(count, 1)
        self.assertAlmostEqual(float(s.sum()), 1.0)
        s, count = fit(
            codes,
            torch.ones(1, 2),
            torch.ones(2),
            torch.eye(2, dtype=torch.float64),
            torch.tensor([[0.0, -10000.0]], dtype=torch.float64),
            4,
            signed=True,
        )
        self.assertEqual(count, 1)
        self.assertEqual(s.tolist(), [[2.0**-24, -65504.0 / 8]])

    def test_signed_endpoints(self):
        for bits in (3, 4):
            with self.subTest(bits=bits), torch.inference_mode():
                limit = 2 ** (bits - 1)
                steps = torch.tensor([[-0.25, 0.5]]).expand(32, 2).contiguous()
                zeros = torch.full_like(steps, limit)
                codes = torch.tensor([-limit, limit - 1.0]).repeat(32, 2, 64)
                w = (codes * steps[:, :, None]).flatten(1)
                actual = signed_proposal(
                    w, torch.eye(256), steps, zeros, config("cpu", bits), {}, nsamples=512
                )
                self.assertTrue(torch.equal(codes, actual))
                self.assertTrue(torch.equal(pack(codes, bits), pack(actual, bits)))

    def test_invalid_inputs(self):
        for options in (
            {"inputs": self.x, "gram": torch.eye(256)},
            {"inputs": self.x[:, :12]},
            {"gram": torch.eye(256)},
            {"gram": torch.zeros(256, 256), "nsamples": 20},
        ):
            with self.assertRaises(ValueError):
                quantize(self.w, bits=4, **options)


if __name__ == "__main__":
    unittest.main()
