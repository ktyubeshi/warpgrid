import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

try:
    import torch

    from tools import mg_colab as probe
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "safetensors", "tokenizers", "requests"}:
        raise
    raise unittest.SkipTest("optional Colab dependencies missing") from exc


class TestColab(unittest.TestCase):
    def test_packing_and_fractional_offset(self):
        p = torch.tensor([[0xF2] * 128 + [0xA1] * 128], dtype=torch.uint8)
        y = probe.unpack(p, torch.tensor([[-0.5, 0.25]]), torch.tensor([[2.0, 4.0]]))
        self.assertEqual(y[0, :2].tolist(), [3.0, 29.0])
        self.assertEqual(y[0, 256:258].tolist(), [5.0, 41.0])

    def test_prefix_only(self):
        self.assertEqual(probe.matches([1, 9, 3], [1, 2, 3]), 1)
        self.assertEqual(probe.matches([1, 2, 3], [1]), 1)

    def test_sweep_shares_target(self):
        calls = []

        class Fake:
            def target(self, ids):
                calls.append(ids.copy())
                return len(ids), torch.ones(1, 2)

            def linear(self, x, name):
                return x

            def weight(self, name):
                return 1.0

            def draft(self, ctx, anchor, gains):
                return torch.eye(6)[2:5]

        stream = io.StringIO()
        with redirect_stdout(stream):
            probe.evaluate(
                Fake(),
                SimpleNamespace(verify_k=3, sweep=True),
                SimpleNamespace(decode=str),
                [0],
                "test",
                0,
                [1.0] * 10,
                "cpu",
                0,
            )
        rows = [
            json.loads(x) for x in stream.getvalue().splitlines() if x.startswith("{")
        ]
        self.assertEqual(len(rows), 20)
        self.assertEqual(len({r["WARPGRID_MG_DF2_GAINS"] for r in rows}), 20)
        self.assertEqual(calls, [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3]])
        self.assertTrue(all(r["trial_matches"] == 3 for r in rows))
