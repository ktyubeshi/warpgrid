import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.mg_wave15_input import digest
from tools.mg_wave17_rows import prepare


class Wave17Windows(unittest.TestCase):
    def setUp(self):
        self.prompt = list(range(164))
        self.output = list(range(164, 292))
        self.history = self.prompt + self.output
        self.plain = dict(prompt_ids=self.prompt, gen_ids=self.output,
                          prompt_sha256=digest(self.prompt), output_sha256=digest(self.output))

    def test_at_input(self):
        values = prepare(self.plain, [1, 3, 4, 8, 16], at_input=197)
        self.assertEqual(values, prepare(self.plain, list(values), generated=35))
        for w, (header, tokens) in values.items():
            self.assertEqual(header, (164, 197, w, 0))
            self.assertEqual(tokens, self.history[:197+w])

    def test_known_history_discards_unaccepted_drafts(self):
        wave15 = "164 196 8 1\n" + " ".join(map(str, self.history[:198] + [99]*6))
        for m, (header, tokens) in prepare(self.plain, [1, 3, 4, 8, 16], wave15=wave15).items():
            p, pos, width, row = header
            self.assertEqual(pos + row, 197)
            self.assertEqual(pos + row + 2 - p, 35)
            self.assertEqual(row, min(1, m-1))
            self.assertEqual(width, m)
            self.assertEqual(tokens, self.history[:pos+m])

    def test_end_shift_and_corruption(self):
        header, _ = prepare(self.plain, [16], generated=128)[16]
        self.assertEqual(header, (164, 275, 16, 15))
        for width in (0, 9, 15, 17):
            with self.assertRaises(ValueError):
                prepare(self.plain, [width], at_input=197)
        for index in (0, 1, 129):
            with self.assertRaises(ValueError):
                prepare(self.plain, [3], generated=index)
        bad = "164 197 8 0\n" + " ".join(map(str, self.history[:197] + [88]*8))
        with self.assertRaises(ValueError):
            prepare(self.plain, [3], wave15=bad)
        with self.assertRaises(ValueError):
            prepare(dict(self.plain, output_sha256="bad"), [3], generated=35)


    def test_private_files_and_public_metadata(self):
        script = Path(__file__).resolve().parents[2] / "tools" / "mg_wave17_rows.py"
        with tempfile.TemporaryDirectory() as temp:
            inp, out = Path(temp) / "dump.json", Path(temp) / "rows"
            inp.write_text(json.dumps(self.plain))
            args = [sys.executable, "-B", str(script), str(inp), "--generated", "35", "--out", str(out)]
            result = subprocess.run(args, check=True, capture_output=True, text=True)
            metadata = [json.loads(s) for s in result.stdout.splitlines()]
            self.assertEqual([m["width"] for m in metadata], [3, 4, 8, 16])
            self.assertEqual(out.stat().st_mode & 0o077, 0)
            for m in metadata:
                path = out / m["file"]
                self.assertEqual(path.stat().st_mode & 0o077, 0)
                fields = list(map(int, path.read_text().split()))
                self.assertEqual(fields[4:], self.history[:197+m["width"]])
                self.assertEqual(m["prefix_sha256"], digest(self.history[:198]))
                self.assertEqual(m["input_sha256"], digest(fields[4:]))
                self.assertEqual(m["generated_1"], 35)
                self.assertFalse(any(isinstance(x, list) for x in m.values()))
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)
