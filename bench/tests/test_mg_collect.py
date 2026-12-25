import unittest
from collections import Counter

from tools.mg_inputs import prompts


class DatasetTest(unittest.TestCase):
    def test_splits(self):
        data = prompts()
        self.assertEqual(len({row["prompt"] for row in data}), 2304)
        self.assertEqual(len({row["id"] for row in data}), 2304)
        self.assertEqual(
            Counter(row["domain"] for row in data),
            dict.fromkeys(["en", "ja", "code"], 768),
        )
        self.assertEqual(len({(row["group"], row["split"]) for row in data}), 64)
        self.assertEqual(len({(row["group"], row["variant"]) for row in data}), 768)

    def test_batch(self):
        try:
            import torch

            from tools.mg_colab import rms, rotate
            from tools.mg_collect import rotate_batch, stats, trim
        except ModuleNotFoundError as error:
            if error.name not in {"torch", "safetensors", "tokenizers", "requests"}:
                raise
            self.skipTest("optional GPU stack")
        x = torch.arange(2 * 3 * 128).float().reshape(1, 2, 3, 128)
        pos = torch.tensor([[-1, 0, 1]])
        a = rotate_batch(x, pos, 500000, 3.87)
        b = rotate(rms(x[0, :, 1:], 3.87), 0, 500000)
        torch.testing.assert_close(a[0, :, 1:], b)
        logits = torch.tensor([[0.0, 1.0, 4.0, 4.0, 2.0, 3.0]])
        ids, lp = stats(logits, torch.tensor([4]))
        self.assertEqual(ids.tolist(), [[2, 3, 5, 4, 1]])
        self.assertEqual(lp[0, -1], 4)
        self.assertAlmostEqual(
            float(lp[0, -2]), float(logits.log_softmax(-1)[0, 4]), places=5
        )
        self.assertEqual(trim([4, 200008, 7]), 2)
