import io
import json
import random
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from bench.tests.test_mg_wave17_server import FAKE
from tools import mg_df2_gains as gains


class GainTests(unittest.TestCase):
    def test_probe(self):
        # Use the existing HTTP fixture, including stderr and /status counters.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text("{}")
            probe = root / "probe"
            extra = """
if os.getenv('WARPGRID_MG_DF2_GAINS'):
    print('[mg-df2-gains] values=' + os.environ['WARPGRID_MG_DF2_GAINS'] +
          ' fused=' + os.environ['WARPGRID_MG_DF2_FUSION'], file=sys.stderr)
"""
            probe.write_text(f"#!{sys.executable}\n" + FAKE.replace("legacy =", extra+"legacy ="))
            probe.chmod(0o700)
            out = root / "run"
            data = root / "prompts.json"
            data.write_text(json.dumps({d: dict(train=[d+"1", d+"2"], test=[d+"3", d+"4"])
                                        for d in ("private_a", "private_b")}))
            args = ["--model", tmp, "--assistant", tmp, "--binary", str(probe), "--tokens", "17",
                    "--data", str(data), "--timeout", "5", "--out", str(out), "--parity-only"]
            with patch.object(gains.server, "check_idle"), redirect_stdout(io.StringIO()):
                gains.main(args)
            self.assertTrue(json.loads((out / "parity.json").read_text())["passed"])
            lines = (out / "observations.jsonl").read_text()
            self.assertNotIn("secret_raw_ids", lines)
            self.assertNotIn("private_a1", lines)
            rows = [json.loads(r) for r in lines.splitlines()]
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(r["score"] == 7 and r["steps"] == 2 for r in rows))

    def test_identical_ids_different_trace(self):
        row = dict(prompt="a", output="b", count=2, finish="length", trace=[{"accepted": 1}])
        other = dict(row, trace=[{"accepted": 0}])
        gains.compare([row], [other])
        with self.assertRaisesRegex(ValueError, "WidthTrace"):
            gains.compare([row], [other], identity=True)
        with self.assertRaisesRegex(ValueError, "output"):
            gains.compare([row], [dict(row, output="c")])

    def test_known_optima(self):
        seen = []
        def evaluate(x, split):
            seen.append((x, split))
            return {d: [4 - (x[0]-opt)**2 - sum((v-1)**2 for v in x[1:])]*3
                    for d, opt in (("ja", .96), ("math", 1.04))}
        rng = random.Random(10)
        train, selected, test = gains.search(evaluate, .04, 1, 2, rng)
        self.assertEqual(len(train), 27)
        self.assertEqual(len(test), 3)
        self.assertEqual(selected["pooled"], gains.ONE)
        self.assertTrue(all(s == "test" for _,s in seen[len(train):]))
        report = gains.summarize(train, selected, test, rng)
        self.assertAlmostEqual(report["pairs"][0]["rms_pp"], 8/10**.5)
        self.assertEqual(report["domain"]["ja"]["within_rms_pp"], 0)
        self.assertGreater(report["domain"]["math"]["pooled"]["delta"], 0)

    def test_disjoint(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            gains.validate({"a": dict(train=["1","2"], test=["3","4"]),
                            "b": dict(train=["5","6"], test=["7"," 2"])})
