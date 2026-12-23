"""CPU-only tests. No tokenizer, server or model is started."""
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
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


def encoder(offset=0):
    # Surrogate IDs exercise captured geometry. The request hash below checks the actual text.
    steps = iter(i for i in range(len(SIZES)) if i != 4)
    ids = ()

    def encode(body):
        nonlocal ids
        i = next(steps)
        common = 3132+offset if i == 8 else len(ids)
        ids = ids[:common] + (i+1,)*(SIZES[i]+offset-common)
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

    def trace(self, path, *, bad_reply=False, drift=False, plan=False, flags=(), offset=0):
        sizes = [n+offset for n in SIZES]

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
                hits = HITS
                if offset:
                    early = [1888, 1984] if geo.first_append == 32 else [1792, 1920]
                    hits = [0, *early, 0, 2120, 2048, 2208, 2048, 2048, 2176, 2048, 2304]
                hit = hits[i] if growing else 0
                n = sizes[i]
                lcp = (3132+offset if i == 8 else sizes[i-1]) if growing and i else 0
                value = 2.0 if not growing and drift else 1.0
                parts = [2048, n-2048] if not hit and n > 2048 else [] if hit == n else [n-hit]
                short = parts[0] if parts and hit % 2048 and parts[0] < 385 else 0
                row = dict(req=i+1 if growing else 1, prompt_count=n, prompt_sha256=turn.digest,
                           lcp=lcp, cached=hit, recomputed=n-hit, prefill_rows=parts,
                           short_tile_rows=short, generated=8, finish="stop", id_range_valid=True,
                           content_sha256=sha256(text.encode()).hexdigest(), reasoning_content_sha256="d"*64,
                           ids_sha256=m.digest(text), logits=dict(sha256=m.digest(value), argmax=12345),
                           verification={}, visible_ms=2, elapsed_ms=4, ttft_ms=1, total_ms=3)
                if geo.direct32_append or geo.direct64_append:
                    panel = {6: 32, 9: 32, 11: 64}.get(i, 0)
                    row["direct_append_panel"] = panel if offset and growing else 0
                if geo.first_append:
                    row["first_append_alignment"] = geo.first_append if offset and i in (1, 2) else 0
                return row, [value, 0.5], text
            yield send

        # Exercise the actual CLI and layout propagation, with no external configuration files.
        config = dict(max_position_embeddings=8192, sliding_window=2048, vocab_size=200000)
        with patch.object(m.long, "measured", measured), patch.object(Path, "read_text", return_value=json.dumps(config)), \
             patch.object(m.server, "exclusive", nullcontext), patch.object(m.server, "check_idle"), \
             patch.object(m.server, "sha", return_value="e"*64), \
             patch.object(m.cache, "tokenizer", return_value=nullcontext(encoder(offset))), redirect_stdout(io.StringIO()):
            return m.main(BASE + TILED + [*flags, "--out", str(path)] + (["--plan"] if plan else []))

    def test_append_flags_and_legacy(self):
        switches = ["--direct32-append", "--direct64-append", "--first-append", "32"]
        args = m.options(BASE + TILED + switches + ["--out", "p"])
        env = {}
        m.long.Progress(args).configure(env)
        for name, value in (("DIRECT32_APPEND", "1"), ("DIRECT64_APPEND", "1"),
                            ("FIRST_APPEND", "32"), ("PREPACK", "off"), ("RESIDENT_BF16", "off")):
            self.assertEqual(env["WARPGRID_MG_"+name], value)
        for extra in (["--draft-k", "3"], ["--layers-per-command", "4"], ["--resident-tiles"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                m.options(BASE + TILED + switches + extra + ["--out", "p"])

        with TemporaryDirectory() as d:
            old, path = Path(d)/"old", Path(d)/"current"
            self.assertEqual(self.trace(old), 0)
            legacy = list(m.wave.records([old]))
            for key in ("first_append", "direct32_append", "direct64_append", "fine_append"):
                del legacy[0][key]
            old.write_text("\n".join(map(json.dumps, legacy)))
            self.assertEqual(self.trace(path, flags=switches), 0)
            plan, rows, ok = m.read(path)
            self.assertTrue(ok and plan["direct32_append"] and plan["direct64_append"])
            self.assertEqual(plan["first_append"], 32)
            self.assertTrue(all(r["first_append_alignment"] == r["direct_append_panel"] == 0 for r in rows))
            self.assertEqual(m.compare([old, path], lambda **_: None), 0)
            original = path.read_text()
            for i, key, bad in ((0, "first_append", 64), (0, "first_append", False),
                                (0, "direct32_append", 1), (0, "append_tiles", False),
                                (0, "resident_tiles", True), (0, "prepack", None),
                                (0, "layers_per_command", 8), (3, "first_append_alignment", 32),
                                (3, "direct_append_panel", 64), (3, "short_tile_rows", 0),
                                (2, "prefill_rows", [2900]), (-2, "direct_append_panel", False)):
                with self.subTest(key=key):
                    data = list(map(json.loads, original.splitlines()))
                    data[i][key] = bad
                    path.write_text("\n".join(map(json.dumps, data)))
                    with self.assertRaises(ValueError):
                        m.read(path)
            for i, key in ((0, "direct64_append"), (0, "first_append"),
                           (3, "first_append_alignment"), (6, "direct_append_panel")):
                data = list(map(json.loads, original.splitlines()))
                del data[i][key]
                path.write_text("\n".join(map(json.dumps, data)))
                with self.assertRaises(ValueError):
                    m.read(path)

    def test_dispatch_evidence(self):
        policy = dict(inplace_reuse="exact+tiled", chunk=2048, k=7, layers_per_command=0, short_tiles=True,
                      partial_tiles=True, append_tiles=True, fine_append=False, resident_tiles=False,
                      prepack="off", resident_bf16="off", direct32_append=True, direct64_append=True)
        for align in (32, 128):
            geo = m.geometry(dict(policy, first_append=align))
            for old, n, pos, panel in ((950, 1007, 928 if align == 32 else 896, 0),
                                       (2200, 2280, 2176, 32), (2320, 2400, 2304, 64)):
                self.assertEqual(m.expected("append", old, n, old, geo), pos)
                row = dict(cached=pos, prompt_count=n, prefill_rows=[n-pos], short_tile_rows=n-pos,
                           direct_append_panel=panel, first_append_alignment=align if not panel else 0)
                m.check_dispatch(row, old, True, geo)
                with self.assertRaises(ValueError):
                    m.check_dispatch(row, old, False, geo)

    def test_fixture_policy_and_dispatches(self):
        # A synthetic shift to a 1915-token start. Real tokenizer counts must be checked with --plan.
        self.assertEqual(len(m.fixture(48).splitlines()), 49)
        self.assertEqual(m.project(96), m.PROJECT)
        self.assertNotEqual(m.trace(48), m.TRACE)
        for extra in (["--fixture-size", "0"], ["--fixture-size", "97"],
                      ["--compare", "a", "b", "--fixture-size", "48"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                m.options(["--out", "p", *extra])
        flags = ["--fixture-size", "48", "--direct32-append", "--direct64-append", "--first-append"]
        with TemporaryDirectory() as d:
            default, plan, left, right = [Path(d)/k for k in "abcd"]
            self.assertEqual(self.trace(default), 0)
            self.assertNotIn("fixture_size", m.read(default)[0])
            self.assertEqual(self.trace(plan, plan=True, flags=flags+["32"], offset=-985), 0)
            header, *inputs = m.wave.records([plan])
            self.assertEqual(header["fixture_size"], 48)
            self.assertEqual(header["trace_sha256"], m.trace(48))
            for align, path in ((32, left), (128, right)):
                self.assertEqual(self.trace(path, flags=flags+[str(align)], offset=-985), 0)
                _, rows, _ = m.read(path)
                self.assertEqual([i for i,r in enumerate(rows, 1) if r["first_append_alignment"]], [2, 3])
                self.assertEqual([(i,r["direct_append_panel"]) for i,r in enumerate(rows, 1)
                                  if r["direct_append_panel"]], [(7, 32), (10, 32), (12, 64)])
                if align == 32:
                    for a, b in zip(inputs, rows[:-1], strict=True):
                        for key in ("direct_append_panel", "first_append_alignment"):
                            self.assertEqual(a["expected_"+key], b[key])
            self.assertEqual(m.compare([left, right], lambda **_: None), 0)
            with self.assertRaisesRegex(ValueError, "different model"):
                m.compare([left, default], lambda **_: None)
            data = list(m.wave.records([left]))
            data[0].update(fixture_size=47, trace_sha256=m.trace(47))
            left.write_text("\n".join(map(json.dumps, data)))
            with self.assertRaisesRegex(ValueError, "wrong fixture"):
                m.read(left)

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
