"""Exercise the long context planner and scorer without a model or a GPU."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import mg_wave17_long as long


def encode(body):
    # One ID per non-space word, including " blue" filler. Use a stable
    # injective mapping here so differing numbers always change the ID.
    ids = [int.from_bytes(s.encode(), "big") for s in body["messages"][0]["content"].split()]
    return tuple([1] * 142 + ids + [2, 3])


class LongContext(unittest.TestCase):
    def test_positions_and_changes(self):
        for n in (4096, 6007, 16384):
            a, b, loc, values = long.make_case(encode, n, 128, 1760)
            ra, rb, rloc, rvalues = long.make_case(encode, n, 128, 1760, edited_first=True)
            self.assertEqual((a, b, loc, values[:2]), (rb, ra, rloc, rvalues[:2]))
            self.assertEqual(values[2:], rvalues[2:][::-1])
            self.assertEqual(len(a.ids), n)
            self.assertEqual(len(b.ids), n)
            self.assertEqual(len(set(values)), 4)
            self.assertTrue(0 < loc[0] < n/10 < loc[1] < n*0.9 <= loc[2] < n)
            self.assertEqual(long.cache.common(a.ids, b.ids), loc[2])
            self.assertEqual(sum(x != y for x, y in zip(a.ids, b.ids)), 1)
            self.assertEqual(a.body["max_tokens"], 128)
            self.assertTrue(a.body["stream"])
            self.assertNotIn(values[-1], a.body["messages"][0]["content"])
            self.assertNotIn(values[-2], b.body["messages"][0]["content"])

    def test_layout(self):
        with tempfile.TemporaryDirectory() as td:
            opts = long.options(["--model", td, "--out", "tmp", "--max-seq-len", "1048576",
                                 "--length", "1048448", "--max-chunk", "512"])
            cfg = Path(td) / "config.json"
            params = dict(vocab_size=202048, max_position_embeddings=1048576, sliding_window=2048)
            cfg.write_text(json.dumps(dict(text_config=params)))
            v, geo = long.layout(opts)
            self.assertEqual(v, 202048)
            self.assertEqual(geo.aligned_chunk, 512)
            self.assertTrue(geo.exact)
            self.assertEqual(geo.df2_ring, 0)
            opts.dflash2 = opts.model
            self.assertEqual(long.layout(opts)[1].df2_ring, 10240)
            for change in (dict(max_position_embeddings=131072), dict(sliding_window=1024)):
                cfg.write_text(json.dumps({**params, **change}))
                with self.assertRaises(ValueError):
                    long.layout(opts)

    def test_limits(self):
        for pair in (["--tokens", "0"], ["--draft-k", "16"], ["--length", "4095"],
                     ["--inplace-reuse", "exact+tiled", "--max-chunk", "512"],
                     ["--length", "1048449", "--max-seq-len", "1048576"],
                     ["--max-seq-len", "1048577"], ["--max-chunk", "0"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                long.options(["--model", "m", "--out", "p"] + pair)

    def test_combined_late_edit(self):
        a = long.cache.Geometry(2048, 10240, 2048, 10240, 2048, exact=True)
        b = long.cache.Geometry(2048, 10240, 2048, 10240, 2048, tiled=True, exact=True)
        self.assertEqual(long.expected_edit_hit(131072, 131022, a), 129024)
        self.assertEqual(long.expected_edit_hit(131072, 131022, b), 130560)
        self.assertEqual(long.expected_edit_hit(1048448, 1048398, a), 1046528)
        self.assertEqual(long.expected_edit_hit(1048448, 1048398, b), 1047936)
        self.assertEqual(long.expected_edit_hit(4097, 4096, b), 4096)
        self.assertEqual(long.expected_edit_hit(4097, 4091, b), 3584)
        self.assertEqual(long.expected_edit_hit(4609, 4444, b), 4224)
        self.assertEqual(long.expected_edit_hit(4608, 4444, b), 4096)
        first, edit, *_ = long.make_case(encode, 4096, 128, 1760)
        pos = long.cache.common(first.ids, edit.ids)
        self.assertEqual(list(long.request_sequence(first, edit, pos, b)),
                         [("cold", first, 0), ("repeat", first, 4096),
                          ("edit", edit, 3584), ("edit_repeat", edit, 4096)])
        self.assertEqual(list(long.request_sequence(first, edit, pos, a))[-1], ("edit", edit, 2048))

    def test_ordered(self):
        expect = ["13245", "32891", "13459"]
        strict = long.score("13245, 32891,13459\n", expect)
        self.assertEqual(strict, dict(ordered=True, matched=[True]*3, exact_format=True))
        self.assertFalse(long.score("13245 32891 13459", expect)["exact_format"])
        for ans in ("13245,32891", "13245,32891,013459", "13459,32891,13245", "13245,32891,13459,13245"):
            self.assertFalse(long.score(ans, expect)["ordered"])

    def test_short_suffix_stays_inside_a_complete_original_call(self):
        base = ["--model", "m", "--out", "o", "--short-tiles"]
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            long.options(base)
        self.assertTrue(long.options(base+["--inplace-reuse", "exact+tiled"]).short_tiles)
        geo = long.cache.Geometry(2048, 10240, 2048, 10240, 2048, True, True, short_tiles=True)
        for n in (4096, 8192, 16384):
            for suffix in (128, 256, 384, 512):
                hit = n-suffix
                self.assertEqual(long.expected_edit_hit(n, hit+70, geo), hit)
                for end in (n, n+1):
                    long.cache.verify_tile(geo, 1, end, end, hit+70, hit)
                with self.assertRaises(ValueError):
                    long.cache.verify_tile(geo, 1, n, n+1, hit+70, hit)
                with self.assertRaises(ValueError):
                    long.cache.verify_tile(geo, 1, n+1, n, hit+70, hit)
            self.assertEqual(long.expected_edit_hit(n-1, n-15, geo), n-512)
            for wrong in (n-384, n-256, n-128):
                with self.assertRaises(ValueError):
                    long.cache.verify_tile(geo, 1, n-1, n-1, n-15, wrong)

    def test_fine_edit_controls(self):
        base = ["--model", "m", "--out", "o", "--short-tiles", "--partial-tiles", "--append-tiles"]
        df = ["--dflash2", "a"]
        for driver in (dict(session=True), dict(edits=True)):
            for flags in (base, base[:-1]+df, base+df+["--draft-k","2"], base+df+["--resident-tiles"],
                          base+df+["--layers-per-command","4"], base+df+["--inplace-reuse","exact"]):
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    long.options(flags+["--fine-edit"], **driver)
            for flags in ([], ["--fine-edit"], ["--fine-edit", "--fine-append", "--first-append", "32"]):
                args = long.options(base+df+flags, **driver)
                env = {}
                long.Progress(args).configure(env)
                self.assertEqual(env.get("WARPGRID_MG_FINE_EDIT"), "1" if flags else None)
                if flags:
                    self.assertEqual((args.resident_bf16, args.prepack), ("off", "off"))

    def test_fine_edit_history(self):
        cache = long.cache
        geo = cache.Geometry(2048,10240,2048,10240,2048,True,True,
                             short_tiles=True,partial_tiles=True,append_tiles=True,fine_edit=True)
        for end in (4096,10240,16384,131072):
            for d in range(1,65):
                rows = (max(d,33)+7)//8*8
                self.assertEqual(long.expected_edit_hit(end,end-d,geo),end-rows)
            self.assertEqual(long.expected_edit_hit(end,end-65,geo),end-128)
            self.assertEqual(geo.append_hit(end,end+57),end)
        self.assertEqual(geo.append_hit(1991,2048),0)
        for off in ("fine_edit", "tiled", "exact", "append_tiles", "short_tiles", "partial_tiles", "df2_window"):
            inactive = cache.Geometry(**(vars(geo) | {off: False}))
            self.assertIsNone(inactive.edit_hit(4096,4096,4057))
        self.assertIsNone(cache.fine_edit_hit(2048,2048,2025))
        self.assertIsNone(cache.fine_edit_hit(4095,4096,4057))
        self.assertIsNone(cache.fine_edit_hit(4096,4096,4096))
        # Dirty verifier wrote eight rows, only one survived.
        n, hit, lcp = 16384, 16344, 16361
        old = cache.Turn({}, (1,)*n)
        new = cache.Turn({}, (1,)*lcp+(2,)+(1,)*(n-lcp-1))
        previous = old, dict(cached=0, generated=2, spec_steps=1)
        state = dict(slot=0, lcp=lcp, hit=hit, committed=n+1, hwm=n+8, ds_start=n+1-10240,
                     ds_end=n+1, source="inplace", reason="ok")
        row = dict(slot=0, cached=hit, cache=state, prefill_rows=[40])
        cache.verify(row, new, previous, geo)
        for change in (dict(ds_start=hit-2047), dict(ds_end=n-1), dict(hwm=hit+8193),
                       dict(lcp=lcp-1), dict(committed=n-1)):
            with self.assertRaises(ValueError):
                cache.verify(dict(row,cache=state | change), new, previous, geo)
        for change in (dict(slots=2), dict(prefill_rows=[32,8]), dict(cache={}), dict(slot=1)):
            with self.assertRaises(ValueError):
                cache.verify(row | change, new, previous, geo)

    def test_fine_edit_dispatch_evidence(self):
        row = dict(prompt_count=131072, cached=131032, lcp=131033, prompt_length_delta=0, prefill_rows=[40])
        events = [b"[mg-fine-edit] base=129024 end=131072 lcp=131033 pos=131032 rows=40",
                  b"[mg-short-tile] pos=131032 rows=40 need=last_greedy",
                  b"[mg-short-tile-df2] pos=131032 rows=40"]
        def check(lines, startup=1, **changes):
            proof = long.ShortTiles(True, True, partial=True, edit=True)
            for tag in ("short_tiled_prefill", "partial_tiled_prefill"):
                proof.observe(f"[mg-startup] {tag}=1 requested=1".encode())
            proof.observe(f"[mg-startup] fine_edit={startup} requested=1".encode())
            for line in lines:
                proof.observe(line)
            result = row | changes
            proof.check(result)
            return result["fine_edit_rows"]
        self.assertEqual(check(events),40)
        self.assertEqual(check([],cached=131072,lcp=131072,prefill_rows=[]),0)
        self.assertEqual(check([],cached=131072,lcp=131072,prompt_count=131129,
                               prompt_length_delta=57,prefill_rows=[57]),0)
        for wrong in (events[::-1], events*2, events[1:], events[:-1], events[::2],
                      [events[0].replace(b"129024",b"126976")]+events[1:]):
            with self.assertRaises(ValueError):
                check(wrong)
        for bad in (dict(startup=0),dict(lcp=131034),dict(prompt_length_delta=1),
                    dict(cached=130944,prefill_rows=[128]),dict(prefill_rows=[40,1])):
            with self.assertRaises(ValueError):
                check(events,**bad)

    def test_first_append_controls(self):
        base = ["--model", "m", "--out", "o", "--dflash2", "a", "--draft-k", "7"]
        policy = ["--short-tiles", "--partial-tiles", "--append-tiles"]
        for mode in (128, 32):
            flag = ["--first-append", str(mode)]
            for extra in (policy[:-1], policy[1:], policy+["--resident-tiles"],
                          policy+["--draft-k", "3"], policy+["--layers-per-command", "4"]):
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    long.options(base + extra + flag, edits=True)
            for more in ([], ["--direct32-append", "--direct64-append", "--fine-append"]):
                args = long.options(base + policy + more + flag, edits=True)
                self.assertEqual(args.first_append, mode)
                env = {}
                long.Progress(args).configure(env)
                self.assertEqual(env["WARPGRID_MG_FIRST_APPEND"], str(mode))
                self.assertEqual(env["WARPGRID_MG_RESIDENT_BF16"], "off")
                self.assertEqual(env["WARPGRID_MG_PREPACK"], "off")
                self.assertEqual("WARPGRID_MG_FINE_APPEND" in env, bool(more))
        for value in ("8", "64", "-1", "0"):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                long.options(base + policy + ["--first-append", value], edits=True)
        args = long.options(base + policy, edits=True)
        env = {}
        long.Progress(args).configure(env)
        self.assertNotIn("WARPGRID_MG_FIRST_APPEND", env)

    def test_first_append_plan_and_chain(self):
        def geometry(align=0, **changes):
            kw = dict(short_tiles=True, partial_tiles=True, append_tiles=True, first_append=align)
            return long.cache.Geometry(2048, 10240, 2048, 10240, 2048, True, True, **(kw | changes))
        for align in (128,32):
            geo = geometry(align)
            for old, new, big, small in ((385,418,384,384),(416,473,384,416),(511,639,384,480),
                                         (512,569,512,512),(900,957,896,896),(960,1017,896,960),
                                         (1536,1593,1536,1536),(1990,2047,1920,1984)):
                self.assertEqual(geo.append_hit(old,new), big if align == 128 else small)
                self.assertEqual(geometry().append_hit(old,new), 0)
            for old,new in ((384,441),(512,544),(512,641),(1991,2048),(1992,2049)):
                self.assertEqual(geo.append_hit(old,new), 0)
            for off in ("short_tiles", "partial_tiles", "append_tiles"):
                self.assertEqual(geometry(align,**{off:False}).append_hit(900,957),0)
            self.assertEqual(geometry(align,nvfp4_tiles=True).append_hit(900,957),0)
            both = geometry(align,fine_append=True,direct32_append=True,direct64_append=True)
            self.assertEqual(both.append_hit(2219,2276),2208)
            self.assertEqual(both.append_hit(2352,2409),2304)
            self.assertEqual(both.append_hit(3146,3203),3144)
            self.assertEqual([both.append_hit(a,a+57) for a in (512,569,626,683)],
                             [512,512,512,640] if align == 128 else [512,544,608,672])

    def test_first_append_dispatch_evidence(self):
        for align, prev, pos, end in ((128,900,896,957),(32,960,960,1017),(128,511,384,639),(32,511,480,639)):
            rows = end-pos
            row = dict(prompt_count=end, cached=pos, lcp=prev, prompt_length_delta=end-prev, prefill_rows=[rows])
            for draft in (False, True):
                def check(events, startup=align, **changes):
                    proof = long.ShortTiles(True, draft, partial=True, first=align)
                    for tag in ("short_tiled_prefill", "partial_tiled_prefill"):
                        proof.observe(f"[mg-startup] {tag}=1 requested=1".encode())
                    proof.observe(f"[mg-startup] first_append={startup} requested={align}".encode())
                    for event in events:
                        proof.observe(event)
                    result = dict(row, **changes)
                    proof.check(result)
                    return result["first_append_alignment"]
                marker = f"[mg-first-append] align={align} previous={prev} pos={pos} rows={rows} cold={end}"
                suffix = f"pos={pos} rows={rows} cold={end}"
                events = [marker.encode(), f"[mg-short-final] {suffix} need=last_greedy".encode()]
                if draft:
                    events.append(f"[mg-short-final-df2] {suffix}".encode())
                self.assertEqual(check(events),align)
                self.assertEqual(check([],cached=0,prefill_rows=[end]),0)
                self.assertEqual(check([],cached=end,prefill_rows=[],lcp=end,prompt_length_delta=0),0)
                for missing in range(len(events)):
                    with self.assertRaises(ValueError):
                        check(events[:missing] + events[missing+1:])
                for altered in (events[::-1],events*2,[marker.replace(f"align={align}","align=64").encode()]+events[1:],
                                [marker.replace(f"cold={end}",f"cold={end-1}").encode()]+events[1:]):
                    with self.assertRaises(ValueError):
                        check(altered)
                for bad in (dict(startup=0),dict(lcp=prev-1),dict(prefill_rows=[rows,1]),
                            dict(prompt_length_delta=end-prev+1),dict(cached=pos-1)):
                    with self.assertRaises(ValueError):
                        check(events,**bad)

    def test_direct_append_controls(self):
        base = ["--model", "m", "--out", "o", "--dflash2", "a", "--draft-k", "7"]
        policy = ["--short-tiles", "--partial-tiles", "--append-tiles"]
        for panel in (32, 64):
            flag = f"--direct{panel}-append"
            for extra in (policy[:-1], policy[1:], policy+["--resident-tiles"],
                          policy+["--draft-k", "3"], policy+["--layers-per-command", "4"]):
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    long.options(base + extra + [flag], edits=True)
            for both in (False, True):
                opts = base + policy + [flag]
                if both:
                    opts += [f"--direct{96-panel}-append", "--fine-append"]
                args = long.options(opts, edits=True)
                self.assertEqual((args.prepack, args.resident_bf16), ("off", "off"))
                env = {}
                long.Progress(args).configure(env)
                self.assertEqual(env[f"WARPGRID_MG_DIRECT{panel}_APPEND"], "1")
                self.assertEqual(f"WARPGRID_MG_DIRECT{96-panel}_APPEND" in env, both)
                self.assertEqual("WARPGRID_MG_FINE_APPEND" in env, both)
                self.assertEqual(env["WARPGRID_MG_RESIDENT_BF16"], "off")
                self.assertEqual(env["WARPGRID_MG_PREPACK"], "off")

    def test_direct_append_geometry_and_chain(self):
        for d32, d64 in ((False, False), (True, False), (False, True), (True, True)):
            geo = long.cache.Geometry(2048, 10240, 2048, 10240, 2048, True, True,
                                      short_tiles=True, append_tiles=True, partial_tiles=True,
                                      direct32_append=d32, direct64_append=d64)
            for base in (2048, 10240):
                for old, end, skip in ((129, 193, 128), (133, 190, 96), (190, 247, 160),
                                       (171, 228, 160), (160, 224, 128), (160, 225, 160),
                                       (129, 256, 128), (257, 289, 256), (304, 361, 256),
                                       (320, 384, 320), (257, 384, 256)):
                    use = d32 if end <= 256 else d64
                    self.assertEqual(geo.append_hit(base+old, base+end), base+(skip if use else 0))
                for old, end in ((76,133), (128,185), (129,136), (247,304), (256,313),
                                 (257,288), (361,418), (385,442), (418,475)):
                    self.assertEqual(geo.append_hit(base+old, base+end), base)
            self.assertEqual(geo.append_hit(171,228), 0)

    def test_direct_append_marker_and_independent_target_assistant(self):
        for prev, pos, end, panel, splits in ((2219,2208,2276,32,4), (10544,10496,10601,64,1)):
            rows = end-pos
            cold = end % 2048
            row = dict(prompt_count=end, cached=pos, lcp=prev, prompt_length_delta=end-prev, prefill_rows=[rows])
            for draft in (False, True):
                def check(events, **changes):
                    proof = long.ShortTiles(True, draft, partial=True, direct32=True, direct64=True)
                    for tag in ("short_tiled_prefill", "partial_tiled_prefill", "direct32_append", "direct64_append"):
                        proof.observe(f"[mg-startup] {tag}=1 requested=1".encode())
                    for event in events:
                        proof.observe(event)
                    result = dict(row, **changes)
                    proof.check(result)
                    self.assertEqual(result["direct_append_panel"], panel)
                marker = f"[mg-direct-append] panel={panel} previous={prev} pos={pos} rows={rows} splits={splits}"
                events = [marker.encode(), f"[mg-short-final] pos={pos} rows={rows} cold={cold} need=last_greedy".encode()]
                if draft:
                    events.append(f"[mg-short-final-df2] pos={pos} rows={rows} cold={cold}".encode())
                check(events)
                for missing in range(len(events)):
                    with self.assertRaises(ValueError):
                        check(events[:missing] + events[missing+1:])
                for altered in (events[::-1], events*2, [marker.replace(f"splits={splits}", "splits=2").encode()] + events[1:]):
                    with self.assertRaises(ValueError):
                        check(altered)
                with self.assertRaises(ValueError):
                    check(events, lcp=prev-1)

    def test_fine_append_controls(self):
        opts = ["--model", "m", "--out", "o", "--grow-to", "0", "--draft-k", "7", "--dflash2", "a",
                "--inplace-reuse", "exact+tiled", "--short-tiles", "--partial-tiles", "--append-tiles", "--fine-append"]
        for flags in (opts[:-2]+opts[-1:], opts+["--draft-k", "15"], opts+["--layers-per-command", "4"],
                      opts+["--resident-tiles"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                long.options(flags, edits=True)
        args = long.options(opts, edits=True)
        self.assertEqual((args.prepack, args.resident_bf16), ("off", "off"))
        observer = long.Progress(args)
        env = {}
        observer.configure(env)
        self.assertEqual(env["WARPGRID_MG_FINE_APPEND"], "1")
        self.assertEqual(env["WARPGRID_MG_PREPACK"], "off")
        geo = long.cache.Geometry(2048, 10240, 2048, 10240, 2048, True, True, short_tiles=True,
                                  append_tiles=True, partial_tiles=True, fine_append=True)
        for a,delta,expected in ((1098,57,1096),(385,33,384),(384,57,0),(1098,7,1024),
                                 (1040,128,1040),(1040,129,1024),(1991,57,1920),(2048,57,2048)):
            self.assertEqual(geo.append_hit(2048+a, 2048+a+delta), 2048+expected)
        self.assertEqual(geo.append_hit(1098, 1155), 0)
        for missing in ("target", "assistant", "fine", None):
            c = long.ShortTiles(True, True, partial=True, fine=True)
            for tag in ["short_tiled_prefill","partial_tiled_prefill","fine_append"]:
                c.observe(f"[mg-startup] {tag}=1 requested=1".encode())
            if missing != "fine":
                c.observe(b"[mg-fine-append] previous=3146 pos=3144 rows=59")
            if missing != "target":
                c.observe(b"[mg-short-final] pos=3144 rows=59 cold=1155 need=last_greedy")
            if missing != "assistant":
                c.observe(b"[mg-short-final-df2] pos=3144 rows=59 cold=1155")
            row = dict(prompt_count=3203, cached=3144, lcp=3146, prompt_length_delta=57, prefill_rows=[59])
            if missing:
                with self.assertRaisesRegex(ValueError, "missing"):
                    c.check(row)
            else:
                c.check(row)
                self.assertEqual(row["short_tile_rows"], 59)

    def test_sse_scores_visible_text_only(self):
        parts = [dict(choices=[dict(delta=dict(reasoning_content="11111,22222,33333"))]),
                 dict(choices=[dict(delta=dict(content="11111, 22222,"))]),
                 dict(choices=[dict(delta=dict(content="44444"), finish_reason="stop")],
                      usage=dict(prompt_tokens=4096, completion_tokens=12, total_tokens=4108,
                                 prompt_tokens_details=dict(cached_tokens=0)))]
        wire = "".join("data: " + json.dumps(x) + "\n\n" for x in parts) + "data: [DONE]\n"
        with patch.object(long.cache, "HTTPConnection") as mocked:
            resp = mocked.return_value.getresponse.return_value
            resp.status = 200
            resp.getheader.return_value = "text/event-stream"
            resp.__iter__.return_value = iter(io.BytesIO(wire.encode()))
            transport = long.Stream(["11111", "22222", "33333"])
            reply = transport(7777, 1, {})
        self.assertEqual(reply["usage"]["completion_tokens"], 12)
        self.assertFalse(transport.stats["ordered"])
        self.assertEqual(transport.stats["matched"], [True, True, False])
        self.assertNotIn("44444", json.dumps(transport.stats))
        self.assertGreaterEqual(transport.stats["elapsed_ms"], transport.stats["visible_ms"])

    def test_nvfp4_tiles_only_on_complete_calls(self):
        cache = long.cache
        geo = cache.Geometry(2048, 10240, 2048, 10240, 2048, tiled=True, exact=True, nvfp4_tiles=True)
        for n, lcp, hit in ((4096, 4095, 3584), (4096, 2111, 2048),
                            (4097, 4095, 3584), (4095, 4094, 2048), (6144, 6055, 5632)):
            self.assertEqual(long.expected_edit_hit(n, lcp, geo), hit)
            if hit % 2048:
                cache.verify_tile(geo, 1, n, n, lcp, hit)
        for before, n, hit in ((4095, 4095, 3456), (4096, 4097, 3584),
                               (4097, 4096, 3584), (4096, 4096, 3712), (4096, 4096, 3456)):
            with self.assertRaises(ValueError):
                cache.verify_tile(geo, 1, before, n, min(before, n) - 1, hit)
        self.assertEqual(geo.append_hit(4096, 4097), 2048)

    def test_nvfp4_startup_requires_native_signal(self):
        base = ["--model", "m", "--out", "o", "--nvfp4-tiles"]
        policy = ["--inplace-reuse", "exact+tiled"]
        assistant = ["--dflash2", "a"]
        for extra in ([], policy, assistant, policy+assistant+["--short-tiles"],
                      policy+assistant+["--draft-k", "15"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                long.options(base + extra)
        args = long.options(base + policy + assistant)
        event = b"[mg-startup] nvfp4_tiled_prefill=1 requested=1\n"
        for lines in ([], [event, event], [event.replace(b"=1 ", b"=0 ")], [event]):
            observer = long.Progress(args)
            env = {}
            observer.configure(env)
            self.assertEqual(env["WARPGRID_MG_NVFP4_TILED_PREFILL"], "1")
            list(observer.capture(lines))
            if lines == [event]:
                observer.verify_native_startup()
            else:
                with self.assertRaisesRegex(ValueError, "NVFP4"):
                    observer.verify_native_startup()

    def test_complete_resident_inventory_only(self):
        base = ["--model", "m", "--out", "o", "--resident-tiles"]
        policy = ["--inplace-reuse", "exact+tiled"]
        assistant = ["--dflash2", "a"]
        for extra in ([], policy+["--layers-per-command", "4"], policy+assistant+["--nvfp4-tiles"],
                      policy+assistant+["--draft-k", "3"], policy+assistant+["--draft-k", "15"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                long.options(base+extra)
        event = (b"[warpgrid] MuseGlimmer resident BF16 all_linear active: "
                 b"260 matrices (46.87 GiB), load_dequant_calls=260\n")
        for extra in ([], assistant):
            opts = long.options(base + policy + extra)
            for lines in ([], [event, event], [event.replace(b"all_linear", b"ffn")],
                          [event.replace(b"260", b"259")], [event]):
                observer = long.Progress(opts)
                env = {}
                observer.configure(env)
                self.assertEqual(env["WARPGRID_MG_RESIDENT_BF16"], "all_linear")
                self.assertEqual(env["WARPGRID_MG_PREPACK"], "off")
                list(observer.capture(lines))
                if lines == [event]:
                    observer.verify_resident_startup()
                else:
                    with self.assertRaisesRegex(ValueError, "resident"):
                        observer.verify_resident_startup()
        for opts in (base+policy+["--resident-control"], base[:-1]+["--resident-control"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                long.options(opts)
        paired = long.Progress(long.options(base[:-1]+policy+["--resident-control"]))
        env = {}
        paired.configure(env)
        self.assertEqual(env["WARPGRID_MG_RESIDENT_BF16"], "off")
        self.assertEqual(env["WARPGRID_MG_PREPACK"], "off")
        paired.verify_resident_startup()
        off = long.Progress(long.options(base[:-1] + policy))
        off.verify_resident_startup()
        list(off.capture([event]))
        with self.assertRaisesRegex(ValueError, "resident"):
            off.verify_resident_startup()

    def test_startup_and_width(self):
        args = long.options(["--model", "m", "--dflash2", "a", "--out", "tmp"])
        observer = long.Progress(args)
        env = {}
        observer.configure(env)
        self.assertEqual(env["WARPGRID_MG_SPEC_POLICY"], "fixed")
        lines = [b"[warpgrid] MuseGlimmer DFlash2 loaded: draft_k=7\n",
                 b"[mg-width] requested=7 selected=7 configured=7 limit=none block=16 scratch_rows=16 source=df2\n",
                 b"other\n"]
        self.assertEqual(list(observer.capture(lines)), lines)
        self.assertEqual(observer.diagnostics()[0], 7)
        self.assertEqual(len(observer.lines), 2)
        observer.lines[0] = observer.lines[0].replace("k=7", "k=3")
        with self.assertRaises(ValueError):
            observer.diagnostics()

    def test_audit_previous_greedy_verifier(self):
        n = 131072
        args = long.options(["--model", "m", "--dflash2", "a", "--out", "p",
                             "--inplace-reuse", "exact+tiled"])
        obs = long.Progress(args)
        list(obs.capture([
            b"[mg-startup] inplace_reuse=exact+tiled requested=exact+tiled",
            b"[warpgrid] MuseGlimmer DFlash2 loaded: draft_k=7",
            b"[mg-width] requested=7 selected=7 configured=7 limit=none block=16 scratch_rows=16 source=df2",
            b"[mg-round] req=1 slot=0 i=0 pos=131072 remaining=127 planned=7 actual=7 verified=7 "
            b"rows=8 accepted=0 committed=1 source=chained limit=none end=eos",
            b"[mg-id-range] req=1 count=2 vocab=202048 invalid=0"]))
        prior = dict(req=1, slot=0, prompt_count=n, generated=2, spec_steps=1, cached=0,
                     cache=dict(hwm=0), total_ms=10, ttft_ms=5, finish="stop")
        totals = dict(steps=1, drafted=7, accepted=0)
        obs.verify_request(prior, totals, args, 202048)
        previous = long.cache.Turn(dict(temperature=0), ()), prior
        list(obs.capture([b"[mg-id-range] req=2 count=1 vocab=202048 invalid=0"]))
        state = dict(hwm=n+8, committed=n+1, ds_start=n+1-10240, ds_end=n+1)
        row = dict(prior, req=2, generated=1, spec_steps=0, cached=n-40)
        for wrong in (dict(hwm=n+1), dict(ds_end=n), dict(ds_end=n+2)):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                obs.verify_request(dict(row, cache=state | wrong), totals, args, 202048, previous)
        obs.verify_request(dict(row, cache=state), totals, args, 202048, previous)

    def test_audit_replay_and_scalar_tail(self):
        n = 16384
        prior = dict(req=3, prompt_count=n, generated=1, cached=n, spec_steps=0, cache=dict(hwm=n+141))
        state = dict(hwm=n+141, committed=n, ds_start=n+141-10240, ds_end=n)

        def check(rounds=(), **change):
            long.verify_previous_writes(dict(req=4, cache=state | change), prior, rounds)

        check()  # Zero prefill, first-token stop, older physical writes survive.
        with self.assertRaises(ValueError):
            check(hwm=n)
        prior.update(cached=0, generated=4, spec_steps=2)
        # A miss resets the inherited high water. The first full round wrote
        # beyond a shorter last round and the trailing scalar input.
        rounds = [dict(pos=n, rows=8, committed=1), dict(pos=n+1, rows=2, committed=1)]
        state.update(hwm=n+8, committed=n+3, ds_start=n+3-10240, ds_end=n+3)
        check(rounds)
        check(rounds, ds_start=-1, ds_end=0)  # Explicit invalidation on scalar fallback.
        with self.assertRaises(ValueError):
            check(rounds, hwm=n+3)
        with self.assertRaises(ValueError):
            check(rounds, ds_end=n+2)
        with self.assertRaises(ValueError):
            check(rounds[:1])
        prior.update(generated=3)
        check(rounds, committed=n+2, ds_end=n+2)  # Last output is never a required input.
        with self.assertRaises(ValueError):
            check(rounds, ds_start=-1, ds_end=0)

    def test_verify_near_limit(self):
        def run(*, budget=128, k=7, end="eos", req=1, invalid=0, count=7, dirty=False,
                slot=0, extra="", draft=True, emit=True, hwm=0, mode="exact", effective=None):
            opts = long.options(["--model", "m", "--out", "p", "--max-seq-len", "1048576",
                                 "--length", "1048448", "--tokens", str(budget), "--inplace-reuse", mode]
                                + (["--dflash2", "a"] if draft else []))
            obs = long.Progress(opts)
            lines = [f"[mg-startup] inplace_reuse={effective or mode} requested={mode}"]
            if draft:
                lines += ["[warpgrid] MuseGlimmer DFlash2 loaded: draft_k=7",
                          "[mg-width] requested=7 selected=7 configured=7 limit=none block=16 scratch_rows=16 source=df2"]
            else:
                lines.append("[mg-width] requested=omitted selected=0 configured=0 limit=none block=0 scratch_rows=16 source=plain")
            if emit:
                limit = "none" if k == 7 else "budget"
                lines.append(f"[mg-round] req={req} slot=0 i=0 pos=1048448 remaining={budget-1} planned=7 "
                             f"actual={k} verified={k} rows={k+1} accepted={k} committed={k+1} "
                             f"source=chained limit={limit} end={end}")
            generated = k + 2 if emit else 2
            lines.append(f"[mg-id-range] req=1 count={generated} vocab=202048 invalid={invalid}")
            list(obs.capture(x.encode() for x in lines + [extra]))
            row = dict(req=1, slot=slot, prompt_count=1048448, generated=generated, spec_steps=int(emit),
                       cache=dict(hwm=hwm), total_ms=10, ttft_ms=11 if dirty else 5,
                       finish="stop" if end == "eos" else "length")
            return obs.verify_request(row, dict(steps=int(emit), accepted=k if emit else 0,
                                                drafted=count if emit else 0), opts, 202048)

        self.assertEqual(run()["widths"], {"7": 1})
        self.assertEqual(run(mode="exact+tiled")["widths"], {"7": 1})
        with self.assertRaisesRegex(ValueError, "missing exact replay"):
            run(mode="exact+tiled", effective="exact")
        self.assertEqual(run(budget=9)["steps"], 1)  # EOS on the last allowed ID.
        self.assertEqual(run(budget=9, end="length")["steps"], 1)
        self.assertEqual(run(budget=5, k=3, count=3, end="length")["widths"], {"3": 1})
        self.assertEqual(run(budget=2, end="length", emit=False)["widths"], {})
        self.assertEqual(run(emit=False, draft=False)["steps"], 0)
        for change in (dict(end="length"), dict(emit=False), dict(k=3, count=3), dict(req=2),
                       dict(invalid=1), dict(count=6), dict(slot=1), dict(hwm=1048577), dict(dirty=True),
                       dict(extra="[mg-elastic-startup] configured=7")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                run(**change)

    def test_signed_and_prose_are_not_exact(self):
        expected = ["13245", "32891", "13459"]
        for content in ("-13245,32891,13459", "Here are the numbers 13245,32891,13459"):
            result = long.score(content, expected)
            self.assertTrue(result["ordered"])
            self.assertFalse(result["exact_format"])


class ShortTiles(unittest.TestCase):
    def test_partial_shortcut_widths_are_rejected(self):
        for rows in (1, 4, 8, 15, 16):
            check = long.ShortTiles(True, False, partial=True)
            check.observe(b"[mg-startup] short_tiled_prefill=1 requested=1")
            check.observe(b"[mg-startup] partial_tiled_prefill=1 requested=1")
            check.observe(f"[mg-short-final] pos=3072 rows={rows} cold={1024+rows} need=last_greedy".encode())
            with self.assertRaisesRegex(ValueError, "unrequested"):
                check.check(dict(cached=3072, prefill_rows=[rows], prompt_count=3072+rows))

    def test_partial_end_matches_both_traces(self):
        for m in (17, 32, 33, 57, 64, 65, 127, 128, 129, 152, 160, 161, 192, 193, 255, 256, 257, 383, 384):
            row = dict(cached=3072, prefill_rows=[m], prompt_count=3072+m)
            def build(change=0):
                check = long.ShortTiles(True, True, partial=True)
                check.observe(b"[mg-startup] short_tiled_prefill=1 requested=1")
                check.observe(b"[mg-startup] partial_tiled_prefill=1 requested=1")
                check.observe(f"[mg-short-final] pos=3072 rows={m} cold={1024+m} need=last_greedy".encode())
                check.observe(f"[mg-short-final-df2] pos=3072 rows={m} cold={1024+m+change}".encode())
                return check
            build().check(row)
            self.assertEqual(row["short_tile_rows"], m)
            with self.assertRaisesRegex(ValueError, "missing"):
                build(1).check(row)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                build().check(dict(row, prompt_count=3072+m+1, prefill_rows=[m, 1]))
            with self.assertRaises(ValueError):
                build().check(dict(row, cached=1024, prompt_count=1024+m))
            with self.assertRaises(ValueError):
                self.monitor().check(row)

    @staticmethod
    def monitor(events=(), enabled=True, draft=True):
        m = long.ShortTiles(enabled, draft)
        if enabled:
            m.observe(b"[mg-startup] short_tiled_prefill=1 requested=1\n")
        for event in events:
            m.observe(event)
        return m

    def test_full_and_partial(self):
        for rows in (128, 256, 384):
            for need, tail in (("last_greedy", []), ("kv_only", [32])):
                pos = 4096-rows
                event = f"[mg-short-tile] pos={pos} rows={rows} need={need}".encode()
                commit = f"[mg-short-tile-df2] pos={pos} rows={rows}".encode()
                row = dict(cached=pos, prefill_rows=[rows]+tail, prompt_count=4096+sum(tail))
                for draft in (True, False):
                    m = self.monitor([event, commit] if draft else [event], draft=draft)
                    m.check(row)
                    self.assertEqual(row["short_tile_rows"], rows)
                    m.check(dict(cached=4096, prefill_rows=[], prompt_count=4096))
                for bad in ([], [event], [commit, event], [event, commit, commit],
                            [event.replace(b"pos=", b"pos=2"), commit]):
                    with self.assertRaises(ValueError):
                        self.monitor(bad).check(row)
                with self.assertRaises(ValueError):
                    self.monitor(enabled=False).check(row)
        for on in (False, True):
            for pos, sizes in ((0, [2048, 128]), (2048, [128]), (3584, [512]), (4096, [])):
                row = dict(cached=pos, prefill_rows=sizes, prompt_count=pos+sum(sizes))
                self.monitor(enabled=on).check(row)
                self.assertEqual(row["short_tile_rows"], 0)
                with self.assertRaises(ValueError):
                    self.monitor([b"[mg-short-tile] malformed"], enabled=on).check(row)
                m = self.monitor(enabled=on)
                m.observe(b"[mg-startup] short_tiled_prefill=0 requested=1")
                with self.assertRaisesRegex(ValueError, "startup"):
                    m.check(row)


class LayerCommands(unittest.TestCase):
    @staticmethod
    def build(limit):
        commands = long.Commands(limit)
        commands.observe(f"[mg-startup] prefill_layers_per_command={limit}\n".encode())
        for pos, rows in ((1024, 512), (1536, 16)):
            for i in range(0, 52, limit):
                commands.observe(f"[mg-prefill-cb] pos={pos} rows={rows} first={i} "
                                 f"end={min(52, i+limit)} gpu_ms=12.345\n".encode())
        return commands

    def test_partition(self):
        for limit in (4, 8, 16):
            monitor = self.build(limit)
            row = dict(cached=1024, prefill_rows=[512, 16, 1], prompt_count=1553)
            monitor.check(row)
            group = row["layer_commands"]
            self.assertEqual(group["count"], 2*((52+limit-1)//limit))
            self.assertAlmostEqual(group["gpu_ms"], group["count"]*12.345)
            self.assertEqual(group["max_gpu_ms"], 12.345)
            row.update(cached=1553, prefill_rows=[])
            monitor.check(row)
            self.assertEqual(row["layer_commands"]["count"], 0)
            self.assertIsNone(row["layer_commands"]["max_gpu_ms"])

    def test_missing_or_wrong_commands(self):
        for mode in ("missing", "late", "startup", "badtime", "duplicate"):
            monitor = self.build(8)
            if mode == "startup":
                monitor.loaded.clear()
            elif mode == "badtime":
                monitor.events.pop()
                monitor.observe(b"[mg-prefill-cb] pos=1536 rows=16 first=48 end=52 gpu_ms=nan")
            elif mode == "missing":
                monitor.events.pop(0)
            elif mode == "late":
                monitor.events.reverse()
            else:
                monitor.events[0] = monitor.events[1]
            with self.assertRaises(ValueError):
                monitor.check(dict(cached=1024, prefill_rows=[512, 16], prompt_count=1552))
