"""In-memory tiny edits and replay checks, without a tokenizer build or a server."""
from contextlib import contextmanager, nullcontext, redirect_stderr
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import io
import json
import unittest
from unittest.mock import patch

from tools import mg_wave17_edits as edits

BASE = ["--model", "m", "--draft-k", "7", "--dflash2", "d", "--out", "o"]


def encode(body):
    return tuple("".join(m["content"] for m in body["messages"]).encode())


class TinyEdits(unittest.TestCase):
    def test_fixture(self):
        args = edits.long.options(BASE, edits=True)
        self.assertEqual((args.steps, args.lines, args.seed, args.tokens, args.max_seq_len),
                         (32, 192, 1760, 128, 32768))
        trace = []

        def visit(step, turn, fix, lcp):
            self.assertEqual(len(turn.body["messages"]), 2*step-1)
            self.assertEqual(fix.op, "+++---^^^"[(step-1) % 9])
            trace.append((turn.body, fix.answer))
            return fix.answer

        edits.exchange(args, encode, visit)
        # The entire canonical history, including the initial helper formulas and exact instructions.
        self.assertEqual(hashlib.sha256(json.dumps(trace, sort_keys=True).encode()).hexdigest(),
                         "3ecbe4f573e745ec4516a2d08ab1c0be391e5f4f12713aa0797d82431b9d89ed")

    def test_limits(self):
        for extra in (["--lines", "0"], ["--steps", "898"], ["--steps", "0"], ["--length", "4096"],
                      ["--tokens", "2049"], ["--max-seq-len", "1048577"], ["--edited-first"],
                      ["--grow-to", "-16384"], ["--grow-to", "8192"], ["--grow-to", "32768"],
                      ["--grow-to", "147456", "--max-seq-len", "150000"],
                      ["--partial-tiles"], ["--append-tiles", "--inplace-reuse", "exact"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                edits.long.options(BASE + extra, edits=True)
        args = edits.long.options(BASE + ["--steps", "2"], edits=True)
        args.max_seq_len = 4096
        with self.assertRaisesRegex(ValueError, "context"):
            edits.exchange(args, encode, lambda *_: self.fail("overlong input dispatched"))
        args.lines = 1
        with self.assertRaisesRegex(ValueError, "extend"):
            edits.exchange(args, lambda body: (1, 2), lambda *_: "reply")
        with self.assertRaisesRegex(ValueError, "visible"):
            edits.exchange(args, encode, lambda *_: "  ")

    def test_scoring(self):
        f = edits.Fix("^", 719)
        for text, correct, exact, one in [
                (f.answer + "\n", True, True, True),
                ("int adjust_offset(int x){return x^719;}", True, False, True),
                (f.answer.replace("{ ", "{\n"), True, False, False),
                (f.answer.replace("^", "+"), False, False, True),
                (f.answer.replace("719", "0719"), False, False, True),
                ("result: " + f.answer, False, False, True),
                ("```cpp\n" + f.answer + "\n```", False, False, False),
                (f.answer + " // ignored?", False, False, True),
                ("", False, False, False)]:
            self.assertEqual(f.score(text), dict(code_correct=correct, code_exact=exact, one_line=one))

    def test_stream_can_skip_number_scoring(self):
        frames = [dict(choices=[dict(delta=dict(reasoning_content="hidden"))]),
                  dict(choices=[dict(delta=dict(content="visible"), finish_reason="stop")],
                       usage=dict(prompt_tokens=7, completion_tokens=2, total_tokens=9,
                                  prompt_tokens_details=dict(cached_tokens=0)))]
        wire = "".join("data: " + json.dumps(x) + "\n\n" for x in frames) + "data: [DONE]\n"
        with patch.object(edits.cache, "HTTPConnection") as http, patch.object(edits.long, "score") as scorer:
            resp = http.return_value.getresponse.return_value
            resp.status = 200
            resp.getheader.return_value = "text/event-stream"
            resp.__iter__.return_value = iter(io.BytesIO(wire.encode()))
            stream = edits.long.Stream(None)
            stream(7777, 1, {})
        scorer.assert_not_called()
        self.assertEqual(stream.content, "visible")
        self.assertEqual(set(stream.stats), {"visible_ms", "elapsed_ms"})

    def exercise(self, fault=None, *, grow=False, reference=None, pin=None, advanced=False, fresh=0):
        options = ["--fresh-each"] if fresh else []
        args = edits.long.options(BASE + options + ["--steps", str(fresh or 3), "--lines",
                                         "192" if fresh else "64", "--short-tiles",
                                         "--append-tiles", "--partial-tiles"] +
                                  (["--fine-append"] if advanced else []), edits=True)
        args.reference, args.reference_sha256 = reference, pin
        self.servers, self.calls = [], 0
        args.plan = fault == "plan"
        args.length = 16384 if grow else 0
        geo = edits.cache.Geometry(2048, 10240, 2048, 10240, 2048, tiled=True, exact=True,
                                   short_tiles=True, append_tiles=True, partial_tiles=True, fine_append=advanced)
        replies, sent, rows = [], [], []
        self.rows = rows
        vocabulary = {}

        def words(body):
            # Like the real chat template, start a reply with the same ID
            # that will begin its message in the next turn.
            ids = [1] * 140
            for m in body["messages"]:
                ids.append(2 if m["role"] == "user" else 3)
                ids.extend(vocabulary.setdefault(w, len(vocabulary)+5) for w in m["content"].split())
                ids.append(4)
            return tuple(ids + [3])

        def shaped(body):
            # The real 192-line fixture starts at 3089 and grows by 57 per pair.
            ids = []
            for i, m in enumerate(body["messages"]):
                count = 3089 if not i else 25 if m["role"] == "assistant" else 32
                ids.extend((hashlib.sha256(m["content"].encode()).digest()*100)[:count])
            return tuple(ids)

        active = False

        @contextmanager
        def measured(args, emit, vocab, geometry, *, growing=False, label="server"):
            nonlocal active
            self.assertFalse(active)
            active = True
            self.servers.append(label)
            index = len(self.servers) - 2
            bad = fault if fresh and index == 1 else None  # corrupt the middle replay only
            if bad != "no_start":
                emit(phase=label, configured_k=7, binary_sha256=("0" if bad == "binary" else "a")*64, kv_mib=512)

            def send(turn, expected):
                self.calls += 1
                if expected is not None:
                    self.assertTrue(grow and growing)
                    visible = " " + ", ".join(expected) + " "
                    lcp = edits.cache.common(sent[-1].ids, turn.ids) if sent else 0
                    old = len(sent[-1].ids) if sent else 0
                    sent.append(turn)
                    replies.append(visible)
                elif growing:
                    if sent:
                        self.assertEqual(turn.body["messages"][-2], dict(role="assistant", content=replies[-1]))
                    text = turn.body["messages"][-1]["content"].split("must now be ")[1].split(".")[0]
                    visible = f"int adjust_offset(int x){{return {text};}}"
                    if not sent and fault in ("wrong", "lines"):
                        visible = "SECRET" if fault == "wrong" else visible.replace("{", "{\n")
                    lcp = len(sent[-1].ids) if sent else 0
                    sent.append(turn)
                    replies.append(visible)
                else:
                    self.assertIs(turn, sent[index if fresh else -1])
                    visible, lcp = replies[index if fresh else -1], 0
                    if bad == "body":
                        visible = " " + visible  # same answer, different bytes
                    if bad == "wrong_code":
                        visible = "SECRET"
                n = len(turn.ids)
                if expected is not None and n == old:
                    hit = n if lcp == n else edits.long.expected_edit_hit(n, lcp, geometry)
                else:
                    hit = geometry.append_hit(lcp, n) if lcp else 0
                row = dict(prompt_count=n, prompt_sha256=turn.digest, lcp=lcp, cached=hit,
                           finish="stop", generated=20, content_sha256=hashlib.sha256(visible.encode()).hexdigest(),
                           reasoning_content_sha256="a"*64, ids_sha256="b"*64, logits=dict(sha256="c"*64, argmax=1),
                           visible_ms=3, elapsed_ms=4)
                req = len(sent) if growing else 1
                used = len(sent[-2].ids)+19 if req > 1 else 0
                source = "inplace" if hit else "none"
                reason = "ok" if hit else "partition" if used else "cold"
                parts, pos = [], hit
                while pos < n:
                    parts.append(min(n-pos, 2048-pos%2048))
                    pos += parts[-1]
                row.update(req=req, slot=0, id_range_valid=True, prefill_rows=parts, prefill_cut=0,
                           recomputed=n-hit, tile_rows_reused=0 if hit == n else hit%2048,
                           selected_rewind=used-hit if hit else None, ttft_ms=2, total_ms=3,
                           short_tile_rows=parts[0] if parts and parts[0]<385 and hit%2048 else 0,
                           source=source, reason=reason, spec_steps=3,
                           cache=dict(req=req, slot=0, source=source, reason=reason, hwm=used, committed=used,
                                      ds_start=0 if used else -1, ds_end=used, hit=hit, lcp=lcp),
                           verification=dict(prompt_tokens=n, completion_tokens=20, finish_reason="stop",
                                             steps=3, drafted=21, accepted=16, committed=19, first_verify_rows=8,
                                             widths={"7":3}, planned_widths={"7":3}, draft_widths={"7":3},
                                             verify_rows={"8":3}, shorten_reasons={}))
                row["logits"].update(req=req, finite=1, count=2, top1_top2_gap=1.0)
                previous = len(sent[-2].ids) if req > 1 else 0
                row.update(candidate=lcp, prompt_length_delta=n-previous, retained_from=max(0, used-10240),
                           prompt_rewind=previous-lcp if used else None, physical_rewind=used-lcp if used else None,
                           committed_rewind=used-lcp if used else None)
                if expected is not None:
                    row.update(exact_format=fault != "history_wrong", ordered=True, matched=[True]*len(expected), prompt_length_delta=n-old)
                    if fault == "history_stop":
                        row["finish"] = "length"
                    if fault == "history_replay" and n == lcp:
                        row["ids_sha256"] = "e"*64
                if not growing and fault == "ids":
                    row["ids_sha256"] = "d"*64
                if fault == "stop":
                    row["finish"] = "length"
                if fault == "hit" and lcp:
                    row["cached"] += 128
                if fault == "timing":
                    row["visible_ms"] = None
                values = [1., 2.]
                if bad == "logits":
                    row["logits"]["sha256"] = "0"*64
                if bad == "argmax":
                    row["logits"]["argmax"] = 0
                if bad == "state":
                    row["cache"]["hwm"] = 100
                if bad == "changed":
                    turn.body["temperature"] = 0.2
                if bad == "numeric":
                    values[0] += 0.125
                if bad == "truncated":
                    values.pop()
                if bad in ("req", "cached", "prompt_count", "generated"):
                    row[bad] += 1
                if bad in ("prompt_sha256", "ids_sha256", "reasoning_content_sha256"):
                    row[bad] = "0"*64
                if bad == "finish":
                    row["finish"] = "length"
                return row, values, visible
            try:
                yield send
            finally:
                active = False
            if growing and fault == "saved":
                sent[1].body["temperature"] = 0.1

        with patch.object(edits.long, "layout", return_value=(2, geo)), \
                patch.object(edits.cache, "tokenizer", return_value=nullcontext(shaped if fresh else words if grow else encode)), \
                patch.object(edits.server, "sha", return_value="a"*64), \
                patch.object(edits.server, "exclusive", return_value=nullcontext()) as lock, \
                patch.object(edits.server, "check_idle"), patch.object(edits.long, "measured", measured):
            edits.run(args, lambda **r: rows.append(r))
        if args.plan:
            lock.assert_not_called()

    def test_fresh_each_options(self):
        args = edits.long.options(BASE + ["--fresh-each"], edits=True)
        self.assertEqual((args.steps, args.resident_bf16, args.prepack), (32, "off", "off"))
        for extra in (["--plan"], ["--reference", "r"], ["--reference-sha256", "a"*64],
                      ["--grow-to", "16384"], ["--max-seq-len", "135168"], ["--steps", "33"],
                      ["--resident-tiles"], ["--layers-per-command", "4"], ["--draft-k", "3"],
                      ["--inplace-reuse", "exact"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                edits.long.options(BASE + ["--fresh-each"] + extra, edits=True)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            edits.long.options(["--model", "m", "--out", "o", "--fresh-each"], edits=True)

    def test_one_fresh_server_per_saved_edit(self):
        for advanced, expected in ((False, 8336), (True, 6360)):
            self.exercise(fresh=32, advanced=advanced)
            self.assertEqual(self.servers, ["server"] + ["fresh_server"]*32)
            self.assertEqual(self.calls, 64)
            self.assertEqual([r["phase"] for r in self.rows],
                             ["plan", "server"] + ["edit"]*32 + ["fresh_server", "fresh"]*32 + ["summary"])
            self.assertTrue(self.rows[0]["fresh_each"])
            self.assertEqual(self.rows[0]["first_logits_vocab"], 2)
            hot, cold = self.rows[2:34], self.rows[35:-1:2]
            self.assertEqual(sum(r["recomputed"] for r in hot), expected)
            for i, (a, b) in enumerate(zip(hot, cold), 1):
                self.assertEqual((a["step"], b["step"], b["req"], b["cached"]), (i, i, 1, 0))
                for k in ("request_sha256", "prompt_sha256", "prompt_count", "ids_sha256"):
                    self.assertEqual(a[k], b[k])
                self.assertTrue(all(b["comparison"][k] for k in edits.MATCH))
                self.assertEqual(b["comparison"]["max_abs"], 0.0)
            summary = self.rows[-1]
            self.assertEqual([summary[k] for k in ("checked", "fresh_checked", "correct", "one_line", "stopped")],
                             [32]*5)
            self.assertEqual(summary["exact"], 0)  # actual replies differ from canonical whitespace
            self.assertTrue(summary["reference_valid"])
            self.assertEqual(summary["relative_l2"], 0.0)
            for private in ("adjust_offset", "messages", '"argmax"', "return x"):
                self.assertNotIn(private, json.dumps(self.rows))
        with TemporaryDirectory() as folder:
            path = Path(folder)/"each.jsonl"
            self.exercise(fresh=3)
            self.save(path, self.rows)
            with self.assertRaises(ValueError):
                self.exercise(reference=path)
            self.assertFalse(self.servers)

    def test_middle_failure_survives_matching_final_edit(self):
        for fault, key in (("ids_sha256", "ids_match"), ("argmax", "argmax_match"),
                           ("logits", "logits_match"), ("numeric", "max_abs"), ("body", "response_match"),
                           ("generated", "response_match"), ("finish", "response_match"),
                           ("wrong_code", "response_match"), ("reasoning_content_sha256", "response_match")):
            with self.subTest(fault=fault):
                with self.assertRaisesRegex(ValueError, "fresh replay"):
                    self.exercise(fault, fresh=3)
                self.assertEqual(self.calls, 6)
                middle, final, summary = self.rows[-4], self.rows[-2], self.rows[-1]
                value = 0.125 if key == "max_abs" else False
                self.assertEqual(middle["comparison"][key], value)
                self.assertEqual(summary[key], value)
                self.assertEqual(final["comparison"][key], 0.0 if key == "max_abs" else True)
                self.assertNotIn("SECRET", json.dumps(self.rows))

    def test_incomplete_or_contaminated_fresh_replay(self):
        for fault in ("binary", "no_start", "saved", "changed", "req", "cached", "state", "prompt_count",
                      "prompt_sha256", "truncated", "wrong", "lines", "stop"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.exercise(fault, fresh=3)
            self.assertNotIn("SECRET", json.dumps(self.rows))

    def test_edits_after_growth_continue_the_same_slot(self):
        self.exercise("plan", grow=True)
        self.assertEqual([r["phase"] for r in self.rows[-4:]], ["history_geometry"] + ["input"]*3)
        self.exercise(grow=True)
        self.assertEqual(sum(r["phase"] == "server" for r in self.rows), 1)
        geometry, = (r for r in self.rows if r["phase"] == "history_geometry")
        self.assertEqual((geometry["correct"], geometry["stopped"]), (11, 11))
        first = next(r for r in self.rows if r["phase"] == "edit")
        self.assertEqual((first["lcp"], first["cached"]), (16384, 16384))
        self.assertEqual(self.rows[-2]["cached"], 0)
        self.assertTrue(self.rows[-1]["ids_match"])
        for fault in ("history_wrong", "history_stop", "history_replay"):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "history|replay"):
                self.exercise(fault, grow=True)
            self.assertNotIn("edit", [r["phase"] for r in self.rows])

    def test_plan_and_live_history(self):
        self.exercise("plan")
        self.assertEqual([r["phase"] for r in self.rows], ["plan"] + ["input"]*3)
        self.assertTrue(self.rows[0]["planned_only"])
        self.exercise()
        self.assertEqual([r["phase"] for r in self.rows],
                         ["plan", "server", "edit", "edit", "edit", "reference_server", "reference", "summary"])
        summary = self.rows[-1]
        self.assertEqual((summary["correct"], summary["exact"], summary["one_line"]), (3, 0, 3))
        self.assertNotIn("adjust_offset", json.dumps(self.rows))
        self.assertGreater(self.rows[3]["expected_hit"], 0)
        self.assertTrue(summary["ids_match"] and summary["logits_match"])

    def test_archived_instead_of_fresh(self):
        args = edits.long.options(BASE + ["--reference", "r", "--reference-sha256", "a"*64], edits=True)
        self.assertEqual((args.reference, args.reference_sha256), (Path("r"), "a"*64))
        for extra in (["--reference", "x", "--plan"], ["--reference-sha256", "a"*64],
                      ["--reference", "x", "--resident-tiles"], ["--reference", "x", "--layers-per-command", "4"],
                      ["--reference", "x", "--reference-sha256", "short"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                edits.long.options(BASE+extra, edits=True)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"ref.jsonl"
            self.exercise(grow=True)
            fresh = self.rows
            for key in ("direct32_append", "direct64_append", "first_append", "fine_append",
                        "resident_tiles", "resident_bf16", "prepack"):
                del fresh[0][key]  # complete older stock run
            pin = self.save(path, fresh)
            self.exercise(grow=True, reference=path, advanced=True)
            self.assertEqual(self.servers, ["server"])
            self.assertEqual(self.rows[0]["reference_sha256"], pin)
            self.assertEqual(self.rows[-1]["archived_requests"], 14)
            self.assertFalse(self.rows[-1]["new_cold_run"])
            self.assertNotIn("max_abs", self.rows[-1])
            self.assertTrue(self.rows[-1]["logits_match"])
            self.assertNotIn("reference", [r["phase"] for r in self.rows])
            self.save(path, self.rows)
            with self.assertRaises(ValueError):
                self.exercise(grow=True, reference=path, advanced=True)
            self.assertFalse(self.servers)

    @staticmethod
    def save(path, rows):
        raw = "".join(json.dumps(r)+"\n" for r in rows).encode()
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def test_retained_high_water_after_new_first_append_hit(self):
        # A 524 -> 581 transition missed in the old profile, retained a high
        # water of 624 on a hit. The second request only wrote to 620.
        check = edits.ArchivedReference.check_high_water
        check((0, 624), 620, 624)
        check((624, 0), 624, 620)
        check((0, 624), 682, 682)
        for a, b in ((620, 623), (620, 625), (682, 624)):
            with self.assertRaises(ValueError):
                check((0, 624), a, b)

    def test_reference_pin_and_provenance(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"ref.jsonl"
            self.exercise()
            data = self.rows
            self.save(path, data)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.exercise(reference=path, pin="0"*64)
            data[1]["binary_sha256"] = data[-3]["binary_sha256"] = "b"*64
            pin = self.save(path, data)
            with self.assertRaisesRegex(ValueError, "different probe"):
                self.exercise(reference=path)
            self.exercise(reference=path, pin=pin)
            self.assertEqual(self.rows[0]["reference_binary_sha256"], "b"*64)
            self.assertEqual(self.servers, ["server"])
            data[-3]["binary_sha256"] = "c"*64
            with self.assertRaisesRegex(ValueError, "reference servers"):
                self.exercise(reference=path, pin=self.save(path, data))

    def test_reject_incomplete_or_wrong_reference(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"ref.jsonl"
            self.exercise()
            data = self.rows
            self.save(path, data)
            raw = path.read_bytes()
            for raw in (raw[:-1], raw.replace(b'{"phase":', b'{"phase":"duplicate","phase":', 1)):
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    self.exercise(reference=path)
                self.assertFalse(self.servers)
            for bad in (data[:-1], data[:-3]+data[-2:], data[:3]+data[4:], data[:-2]+[data[-4], data[-1]]):
                self.save(path, bad)
                with self.assertRaises(ValueError):
                    self.exercise(reference=path)
                self.assertFalse(self.servers)
            for index, field in ((0, "direct64_append"), (2, "verification"), (-2, "candidate")):
                bad = deepcopy(data)
                del bad[index][field]
                self.save(path, bad)
                with self.assertRaises(ValueError):
                    self.exercise(reference=path)
                self.assertFalse(self.servers)
            for index, field, value in [
                    (0,"tokenizer_sha256","c"*64), (0,"target_config_sha256","a"*63+"b"),
                    (0,"draft_config_sha256","d"*64), (0,"chunk",512), (0,"planned_only",True),
                    (0,"resident_tiles",True), (1,"configured_k",3), (-1,"checked",2),
                    (-1,"max_abs",0.01), (-2,"cached",1), (-2,"req",2), (-2,"prefill_rows",[]),
                    (-2,"source","snapshot"), (-2,"ids_sha256","d"*64), (-2,"code_correct",False),
                    (-4,"finish","length"), (2,"id_range_valid",False), (2,"source","snapshot"),
                    (2,"spec_steps",1), (2,"prefill_cut",1), (3,"reasoning_content_sha256","9"*64),
                    (3,"content_sha256","9"*64), (3,"prompt_sha256","9"*64)]:
                with self.subTest(index=index, field=field):
                    bad = deepcopy(data)
                    bad[index][field] = value
                    self.save(path, bad)
                    with self.assertRaises(ValueError):
                        self.exercise(reference=path)
                    if field == "prompt_sha256":
                        self.assertEqual(self.calls, 1)  # stopped before sending the changed input
            for index, field, key, value in [(-2,"cache","hwm",1), (-2,"logits","sha256","a"*64),
                                             (2,"verification","drafted",0), (2,"logits","sha256","c"*63+"d")]:
                bad = deepcopy(data)
                bad[index][field][key] = value
                self.save(path, bad)
                with self.assertRaises(ValueError):
                    self.exercise(reference=path)

    def test_failures_are_visible_without_storing_code(self):
        for fault, message in (("wrong", "incorrect"), ("lines", "incorrect"), ("stop", "stop reason"),
                               ("ids", "replay"), ("hit", "prefix"), ("timing", "visible")):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, message):
                self.exercise(fault)
            self.assertNotIn("SECRET", json.dumps(self.rows))
