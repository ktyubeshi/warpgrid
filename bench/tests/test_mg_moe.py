import gzip
import json
import random
import tempfile
import unittest
from pathlib import Path

try:
    import torch

    from tools import mg_moe as m
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "tokenizers", "requests", "safetensors"}:
        raise
    raise unittest.SkipTest("optional Colab dependencies missing") from exc


class MoETest(unittest.TestCase):
    def test_causal(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "trace.gz"
            record = {
                "id": "en",
                "group": 1,
                "domain": "en",
                "split": "train",
                "input_ids": [123],
                "target": list(range(18)),
                "blocks": [{"draft": [1] * 15}] * 2,
            }
            with gzip.open(f, "wt") as out:
                print(json.dumps(record), file=out)
            a, b = m.read_rows(f)
            self.assertEqual(a["prefix"], [123])
            self.assertEqual(a["gold"], list(range(1, 16)))
            self.assertEqual(b["prefix"], [123, *range(16)])
            self.assertEqual(b["anchor"], 16)
            self.assertEqual(b["gold"], [17])

    def test_search(self):
        init = m.initial()
        self.assertEqual(len(set(init)), 21)
        rng = random.Random(42)
        trials = {x: (1.0, 0.0) for x in init}
        for _ in range(100):
            v = m.mutate(trials, rng)
            self.assertNotIn(v, trials)
            self.assertTrue(len(v) == 10 and all(0.9 <= g <= 1.1 for g in v))
            trials[v] = (1.0, 1.0)

    def test_router(self):
        x = torch.zeros(21, 6656)
        labels = torch.arange(21) % 3
        x[torch.arange(21), labels * 52] = 100.0
        train, dev = torch.arange(12), torch.arange(12, 18)
        pred, coef = m.router(x, labels, train, dev)
        labels[18:] = (labels[18:] + 1) % 3
        _, coef2 = m.router(x, labels, train, dev)
        self.assertEqual(coef, coef2)
        self.assertTrue(torch.equal(pred, torch.arange(21) % 3))
        self.assertEqual(coef["size"], 128)

    def test_cluster_interval_and_denominators(self):
        from tools.mg_moe_report import summarize

        data = [
            {
                "domain": d,
                "route": d,
                "group": i,
                "base": 1,
                "shared": 2,
                "labelled": 3,
                "routed": 3,
            }
            for i in range(8)
            for d in m.NAMES
        ]
        s = summarize(data)
        self.assertEqual(s["vs_base_pct"], 200.0)
        self.assertEqual(s["vs_shared_delta"], 1.0)
        self.assertEqual(s["vs_shared_low"], 1.0)
        self.assertEqual(s["vs_shared_high"], 1.0)
