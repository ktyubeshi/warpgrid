import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import mg_df2_replay as replay


# Every capture returns 8 output tokens. A positive alpha0 helps the
# first domain, hurts the second and changes the replay anchor sequence.
WORKER = """
import sys, os, json
def send(**kwargs):
    print(json.dumps(kwargs), flush=True)
send(ready=True, cap=2048, fusion=int(os.environ['WARPGRID_MG_DF2_FUSION']))
samples = []
seen = set()
for line in sys.stdin:
    cmd = json.loads(line)
    if 'messages' in cmd:
        text = cmd['messages'][0]['content']
        assert text not in seen
        seen.add(text)
        samples.append(text[0])
        send(prompt_tokens=10, tokens=8, cache_bytes=100*len(samples))
    elif 'clear' in cmd:
        samples.clear()
        send(cleared=True)
    else:
        gains = list(map(float, cmd['gains'].split(',')))
        assert len(gains) == 10
        rows = []
        for domain in samples:
            diff = (gains[0]-1) * (1 if domain == 'a' else -1)
            rows.append([[10,6,6]] if diff > 0 else
                        [[10,6,2],[13,3,3]] if diff == 0 else
                        [[10,6,0],[11,5,0],[12,4,0],[13,3,3]])
        send(identity=all(g==1 for g in gains), rows=rows)
"""


class ReplayTests(unittest.TestCase):
    def study(self, worker):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root/"config.json").write_text("{}")
        data = root/"prompts.json"
        data.write_text(json.dumps({d: dict(train=[d+"1", d+"2"], test=[d+"3", d+"4"])
                                    for d in ("a-private", "b-private")}))
        binary = root/"worker"
        binary.write_text(f"#!{sys.executable}\n"+worker)
        binary.chmod(0o700)
        out = root/"output"
        with redirect_stdout(io.StringIO()), patch.object(replay.server, "check_idle"):
            replay.main(["--binary", str(binary), "--model", tmp.name, "--assistant", tmp.name,
                         "--out", str(out), "--data", str(data), "--tokens", "8",
                         "--rounds", "0", "--timeout", "5"])
        return out

    def test_live_once_and_cross_evaluation(self):
        out = self.study(WORKER)
        report = json.loads((out/"report.json").read_text())
        self.assertEqual(report["candidates"], 21)
        self.assertEqual(report["gains"]["a-private"][0], 1.04)
        self.assertEqual(report["gains"]["b-private"][0], .96)
        self.assertEqual(report["heldout"]["a-private"]["a-private"], 6)
        self.assertEqual(report["heldout"]["a-private"]["b-private"], .75)
        self.assertEqual(set(json.loads((out/"parity.json").read_text())), {"train","test"})
        observations = (out/"observations.jsonl").read_text()
        self.assertEqual(len(observations.splitlines()), 4*(21+3))
        self.assertNotIn("a-private1", observations)

    def test_bad_identity(self):
        with self.assertRaisesRegex(ValueError, "identity"):
            self.study(WORKER.replace("identity=all(g==1 for g in gains)", "identity=False"))

    def test_trace_bounds(self):
        sample = dict(prompt_tokens=50, tokens=6)
        self.assertEqual(replay.score([[50,4,3]], sample, 7, 6)["score"], 3)
        self.assertEqual(replay.score([[50,7,5]], sample, 7, 15)["score"], 5)
        for trace in ([], [[51,4,4]], [[50,4,0]], [[50,4,5]], [[50,4,3],[54,0,0]]):
            with self.assertRaises(ValueError):
                replay.score(trace, sample, 7, 6)
