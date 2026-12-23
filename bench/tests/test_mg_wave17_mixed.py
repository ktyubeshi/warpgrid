"""CPU-only tests. No tokenizer, server or model is started."""
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from dataclasses import replace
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

    def trace(self, path, *, bad_reply=False, drift=False, plan=False, flags=(), offset=0,
              branch=False, fallback=False, branch_drift=False, full=False):
        sizes = [n+offset for n in SIZES]

        @contextmanager
        def measured(args, emit, vocab, geo, *, label="server", growing=False):
            self.assertFalse(plan)
            emit(phase=label, configured_k=7, binary_sha256="c"*64, kv_mib=1006)
            branch_ref = label == "branch_server"
            index = iter(range(12) if growing else [8 if branch_ref else 11])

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
                if branch and i == 8 and growing and not fallback:
                    hit = 3072
                n = sizes[i]
                lcp = (3132+offset if i == 8 else sizes[i-1]) if growing and i else 0
                value = 2.0 if (not growing and drift) or (branch_ref and branch_drift) else 1.0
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
                if geo.fine_edit:
                    row["fine_edit_rows"] = 0
                if geo.branch_tiles:
                    row["branch_tile_rows"] = n-hit if growing and i == 8 and not fallback else 0
                    row["cache"] = dict(committed=0, hwm=0, ds_start=-1, ds_end=0)
                    if growing and i:
                        end = sizes[i-1]+7
                        row["cache"] = dict(committed=end, hwm=max(sizes[:i])+14, ds_start=0, ds_end=end)
                return row, [value, 0.5], text
            yield send

        # Exercise the actual CLI and layout propagation, with no external configuration files.
        if branch or full:
            flags = [*flags, "--max-seq-len", "16384", "--resident-control"]
        if branch:
            flags.append("--branch-tiles")
        config = dict(max_position_embeddings=16384, sliding_window=2048, vocab_size=200000)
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

    def test_branch_probe_and_cold(self):
        with TemporaryDirectory() as folder:
            a, b, bad = (Path(folder)/k for k in "abc")
            self.assertEqual(self.trace(a, full=True), 0)
            self.assertEqual(self.trace(b, branch=True), 0)
            self.assertEqual(m.compare([a,b], lambda **_:None), 0)
            original = b.read_text()
            self.assertNotIn('"argmax"', original)
            rows = list(map(json.loads, original.splitlines()))
            self.assertEqual(rows[10]["cached"], 3072)
            self.assertEqual(rows[10]["prefill_rows"], [116])
            self.assertEqual(rows[11]["cached"], 3072)
            self.assertEqual(rows[-4]["prefill_rows"], [2048,1140])
            for index,field,value in ((0,"branch_tiles",False), (0,"fine_append",True), (0,"resident_tiles",True),
                                     (0,"k",3), (0,"context",8192), (10,"branch_tile_rows",0), (3,"branch_tile_rows",1),
                                     (10,"prefill_rows",[58,58]), (10,"short_tile_rows",115), (-4,"ids_sha256","1"*64),
                                     (-4,"logits_sha256","1"*64), (-5,"binary_sha256","1"*64),
                                     (-4,"prefill_rows",[3188]), (-1,"branch_fresh",dict(max_abs=1))):
                data = list(map(json.loads, original.splitlines()))
                data[index][field] = value
                bad.write_text("\n".join(map(json.dumps, data)))
                with self.subTest(field=field), self.assertRaises((ValueError, KeyError)):
                    m.read(bad)
            for field,value in (("committed",3376), ("hwm",11265), ("ds_start",1025), ("ds_end",3369)):
                rows = list(map(json.loads, original.splitlines()))
                rows[10]["branch_cache"][field] = value
                bad.write_text("\n".join(map(json.dumps, rows)))
                with self.assertRaises(ValueError):
                    m.read(bad)
            rows = list(map(json.loads, original.splitlines()))
            rows[11]["branch_cache"]["hwm"] = rows[11]["branch_cache"]["committed"]
            bad.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaises(ValueError):
                m.read(bad)
            for kwargs in (dict(fallback=True),dict(branch_drift=True)):
                bad.unlink()
                self.assertEqual(self.trace(bad, branch=True, **kwargs), 2)
                with self.assertRaises((ValueError, KeyError)):
                    m.read(bad)

    def test_branch_controls_and_dispatch(self):
        args = BASE + TILED + ["--max-seq-len", "16384", "--resident-control", "--branch-tiles", "--out", "o"]
        for extra in (["--draft-k","3"], ["--max-seq-len","10240"], ["--first-append","32"], ["--fine-edit"],
                      ["--direct32-append"], ["--direct64-append"], ["--fine-append"], ["--layers-per-command","4"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                m.options(args + extra)
        for key in (*TILED, "--resident-control"):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                m.options([x for x in args if x!=key])
        self.assertFalse(m.options(BASE + TILED + ["--out", "o", "--fine-edit"]).branch_tiles)
        startup = [b"[mg-startup] short_tiled_prefill=1 requested=1",
                   b"[mg-startup] partial_tiled_prefill=1 requested=1",
                   b"[mg-startup] branch_tiles=1 requested=1"]
        trace = [b"[mg-branch-tile] base=2048 previous=3370 matched=3132 pos=3072 rows=116",
                 b"[mg-short-final] pos=3072 rows=116 cold=1140 need=last_greedy",
                 b"[mg-short-final-df2] pos=3072 rows=116 cold=1140"]
        def dispatch(markers, hit=3072):
            observer = m.long.Progress(m.options(args))
            env = {}
            observer.configure(env)
            self.assertEqual(env["WARPGRID_MG_BRANCH_TILES"],"1")
            row = dict(prompt_count=3188, prompt_length_delta=-182, lcp=3132, cached=hit, prefill_rows=[3188-hit])
            for line in markers:
                observer.tiles.observe(line)
            observer.tiles.check(row)
            return row["branch_tile_rows"]
        self.assertEqual(dispatch(startup+trace),116)
        self.assertEqual(dispatch(startup,2048),0)
        for bad in (startup[:-1]+trace, startup+trace[1:], startup+trace[:-1], startup+trace[::-1],
                    startup+trace+[trace[-1]], startup+[trace[0].replace(b"3132",b"3131")]+trace[1:]):
            with self.assertRaises(ValueError):
                dispatch(bad)

    def test_branch_geometry_and_retention(self):
        geo=m.cache.Geometry(2048,10240,2048,10240,2048,True,True,True,True,True,branch_tiles=True)
        for base in (2048,10240,131072):
            for left in range(17,386):
                n=base+1024+left
                self.assertEqual(geo.branch_hit(n+1,n,base+1024),base+1024 if left<=384 else None)
        for prev,n,lcp,hit in ((3370,3188,3187,3072),(3370,3088,3072,2944),(2562,2561,2560,2432),
                               (3370,2560,2559,None),(4096,3188,3132,None),(3370,3370,3132,None),
                               (3188,3370,3132,None),(1322,1140,1084,None),(5400,3188,3132,None)):
            self.assertEqual(geo.branch_hit(prev,n,lcp),hit)
        prior = m.cache.Turn({}, (1,)*3370), dict(cached=0, generated=137, spec_steps=18)
        turn = m.cache.Turn({}, (1,)*3132+(2,)*56)
        cache = dict(slot=0, source="inplace", reason="ok", hit=3072, lcp=3132,
                     committed=3506, hwm=3511, ds_start=0, ds_end=3506)
        row = dict(slot=0, cached=3072, cache=cache, prefill_rows=[116], prefill_cut=0)
        m.cache.verify(row, turn, prior, geo)
        for change in (dict(ds_start=1025),dict(ds_end=3369),dict(hwm=11265)):
            with self.assertRaises(ValueError):
                m.cache.verify(dict(row,cache=cache|change),turn,prior,geo)
        for key in ("branch_tiles","exact","partial_tiles","append_tiles","tiled","short_tiles","df2_window"):
            with self.assertRaises(ValueError):
                m.cache.verify(row,turn,prior,replace(geo,**{key:False}))

    def test_fine_edit_negative_control(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"f"
            self.assertEqual(self.trace(path, flags=("--fine-edit",)), 0)
            plan, rows, _ = m.read(path)
            self.assertTrue(plan["fine_edit"])
            self.assertTrue(all(row["fine_edit_rows"] == 0 for row in rows))
            data = list(map(json.loads, path.read_text().splitlines()))
            data[3]["fine_edit_rows"] = 40
            path.write_text("\n".join(map(json.dumps, data)))
            with self.assertRaisesRegex(ValueError, "append dispatch"):
                m.read(path)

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
