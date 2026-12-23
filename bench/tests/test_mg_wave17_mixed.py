"""CPU-only tests. No tokenizer, server or model is started."""
from contextlib import contextmanager, nullcontext, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import mg_wave17_mixed as m

# Original 512-token-budget request sizes and starts under the 2048-row tiled policy.
SIZES = [2900, 2973, 3014, 3105, 3105, 3194, 3268, 3370, 3188, 3231, 3303, 3404]
HITS = [0, 2816, 2944, 2944, 3105, 3072, 3072, 3200, 2048, 3072, 3200, 3200]
TILED = ["--short-tiles", "--partial-tiles", "--append-tiles"]
BASE = ["--model", "m", "--dflash2", "a"]


def encoder():
    # Surrogate IDs exercise captured geometry. The request hash below checks the actual text.
    steps = iter(i for i in range(len(SIZES)) if i != 4)
    ids = ()

    def encode(body):
        nonlocal ids
        i = next(steps)
        common = 3132 if i == 8 else len(ids)
        ids = ids[:common] + (i+1,)*(SIZES[i]-common)
        return ids
    return encode


class Mixed(unittest.TestCase):
    def test_trace(self):
        args = m.options(BASE + TILED + ["--out", "p", "--plan"])
        self.assertEqual((args.max_seq_len, args.tokens, args.draft_k), (8192, 512, 7))
        geo = m.cache.Geometry(2048, 10240, aligned_chunk=2048, exact=True, tiled=True,
                               short_tiles=True, append_tiles=True, partial_tiles=True)
        bodies, requests = [], []

        def accept(turn, ticket, meta):
            bodies.append(turn.body["messages"])
            requests.append(meta["request_sha256"])
            self.assertEqual(meta["expected_hit"], HITS[meta["step"]-1])
            return ticket.answer

        m.walk(args, encoder(), accept, geo)
        self.assertIs(bodies[3], bodies[4])
        self.assertEqual(bodies[8][:-1], bodies[5][:-1])
        self.assertEqual(sha256("".join(requests).encode()).hexdigest(),
                         "45225bbe160e7215ac8ee6ff873c7d8f4f38518600ca3b374565b82995cd41e9")

    def test_route_options(self):
        flags = BASE + TILED + ["--binary", "probe", "--source-root", "root", "--out", "p"]
        args = m.options(flags)
        self.assertEqual((args.binary.name, args.source_root.name), ("probe", "root"))
        if hasattr(args, "resident_tiles"):
            self.assertEqual(m.options(flags + ["--resident-control"]).resident_bf16, "off")
            self.assertEqual(m.options(flags + ["--resident-tiles"]).resident_bf16, "all_linear")
        if hasattr(args, "fine_append"):
            self.assertTrue(m.options(flags + ["--fine-append"]).fine_append)

    def test_restricted_token_scoring(self):
        item = m.TICKETS[0]
        self.assertTrue(item.score("return subtotal>=2500;")["code_correct"])
        for text in ("returnsubtotal >= 2500;", "return subtotal > = 2500;", "return subtotal >= 02500;",
                     item.answer + " // comment", item.answer + " other();", "```cpp\n" + item.answer + "\n```"):
            self.assertFalse(item.score(text)["code_correct"])
        pair = m.TICKETS[-1]
        score = pair.score(pair.answer.replace("\n", " "))
        self.assertTrue(score["code_correct"])
        self.assertFalse(score["lines_correct"])

    def trace(self, path, *, bad_reply=False, drift=False, plan=False):
        @contextmanager
        def measured(args, emit, vocab, geo, *, label="server", growing=False):
            self.assertFalse(plan)
            emit(phase=label, configured_k=7, binary_sha256="c"*64, kv_mib=1006)
            index = iter(range(12) if growing else [11])

            def send(turn, expected):
                self.assertIsNone(expected)
                i = next(index)
                text = "SECRET" if bad_reply and i == 5 else m.TICKETS[i].answer
                if bad_reply and i == 6:
                    self.assertEqual(turn.body["messages"][-2]["content"], "SECRET")
                hit = HITS[i] if growing else 0
                n = SIZES[i]
                lcp = (3132 if i == 8 else SIZES[i-1]) if growing and i else 0
                value = 2.0 if not growing and drift else 1.0
                row = dict(req=i+1 if growing else 1, prompt_count=n, prompt_sha256=turn.digest,
                           lcp=lcp, cached=hit, recomputed=n-hit, prefill_rows=[] if n == hit else [n-hit],
                           short_tile_rows=0, generated=8, finish="stop", id_range_valid=True,
                           content_sha256=sha256(text.encode()).hexdigest(), reasoning_content_sha256="d"*64,
                           ids_sha256=m.digest(text), logits=dict(sha256=m.digest(value), argmax=12345),
                           verification={}, visible_ms=2, elapsed_ms=4, ttft_ms=1, total_ms=3)
                return row, [value, 0.5], text
            yield send

        geo = m.cache.Geometry(2048, 10240, aligned_chunk=2048, exact=True, tiled=True,
                               short_tiles=True, append_tiles=True, partial_tiles=True)
        with patch.object(m.long, "measured", measured), patch.object(m.long, "layout", return_value=(200000, geo)), \
             patch.object(m.server, "exclusive", nullcontext), patch.object(m.server, "check_idle"), \
             patch.object(m.server, "sha", return_value="e"*64), \
             patch.object(m.cache, "tokenizer", return_value=nullcontext(encoder())), redirect_stdout(io.StringIO()):
            return m.main(BASE + TILED + ["--out", str(path)] + (["--plan"] if plan else []))

    def test_probe_and_hash_only_comparison(self):
        with TemporaryDirectory() as d:
            left, right, wrong, failed, plan = [Path(d)/k for k in "abcde"]
            self.assertEqual(self.trace(plan, plan=True), 0)
            self.assertEqual(self.trace(left), 0)
            self.assertEqual(self.trace(right), 0)
            self.assertEqual(self.trace(wrong, bad_reply=True), 1)
            self.assertEqual(self.trace(failed, drift=True), 2)
            for token in ("SECRET", "return ", '"argmax"', '"logits"', "shop::"):
                self.assertNotIn(token, wrong.read_text())
            rows = []
            emit = lambda **r: rows.append(r)
            self.assertEqual(m.compare([left, right], emit), 0)
            self.assertEqual(m.compare([left, wrong], emit), 2)
            self.assertEqual(rows[-1]["mismatches"], [6, 7, 8])
            self.assertIsNone(rows[-8]["ids_match"])
            for invalid in (failed, plan):
                with self.assertRaises(ValueError):
                    m.read(invalid)
            original = right.read_text()
            for index, key, bad in ((3, "ids_sha256", ""), (3, "prefill_rows", [1]),
                                    (3, "cached", False), (0, "k", True), (0, "short_tiles", False),
                                    (0, "inplace_reuse", "exact"), (0, "chunk", 1024)):
                with self.subTest(key=key):
                    data = list(map(json.loads, original.splitlines()))
                    data[index][key] = bad
                    right.write_text("\n".join(map(json.dumps, data)))
                    with self.assertRaises(ValueError):
                        m.compare([left, right], emit)


if __name__ == "__main__":
    unittest.main()
