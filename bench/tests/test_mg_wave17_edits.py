"""In-memory tiny edits and replay checks, without a tokenizer build or a server."""
from contextlib import contextmanager, nullcontext, redirect_stderr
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

    def exercise(self, fault=None, *, grow=False):
        args = edits.long.options(BASE + ["--steps", "3", "--lines", "64", "--short-tiles",
                                         "--append-tiles", "--partial-tiles"], edits=True)
        args.plan = fault == "plan"
        args.length = 16384 if grow else 0
        geo = edits.cache.Geometry(2048, 10240, 2048, 10240, 2048, tiled=True, exact=True,
                                   short_tiles=True, append_tiles=True, partial_tiles=True)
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

        @contextmanager
        def measured(args, emit, vocab, geometry, *, growing=False, label="server"):
            emit(phase=label)

            def send(turn, expected):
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
                    self.assertIs(turn, sent[-1])
                    visible, lcp = replies[-1], 0
                n = len(turn.ids)
                if expected is not None and n == old:
                    hit = n if lcp == n else edits.long.expected_edit_hit(n, lcp, geometry)
                else:
                    hit = geometry.append_hit(lcp, n) if lcp else 0
                row = dict(prompt_count=n, prompt_sha256=turn.digest, lcp=lcp, cached=hit,
                           finish="stop", generated=20, content_sha256=hashlib.sha256(visible.encode()).hexdigest(),
                           reasoning_content_sha256="a"*64, ids_sha256="b"*64, logits=dict(sha256="c"*64, argmax=1),
                           visible_ms=3, elapsed_ms=4)
                if expected is not None:
                    row.update(exact_format=fault != "history_wrong", prompt_length_delta=n-old)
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
                return row, [1., 2.], visible
            yield send

        with patch.object(edits.long, "layout", return_value=(2, geo)), \
                patch.object(edits.cache, "tokenizer", return_value=nullcontext(words if grow else encode)), \
                patch.object(edits.server, "sha", return_value="a"*64), \
                patch.object(edits.server, "exclusive", return_value=nullcontext()) as lock, \
                patch.object(edits.server, "check_idle"), patch.object(edits.long, "measured", measured):
            edits.run(args, lambda **r: rows.append(r))
        if args.plan:
            lock.assert_not_called()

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

    def test_failures_are_visible_without_storing_code(self):
        for fault, message in (("wrong", "incorrect"), ("lines", "incorrect"), ("stop", "stop reason"),
                               ("ids", "replay"), ("hit", "prefix"), ("timing", "visible")):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, message):
                self.exercise(fault)
            self.assertNotIn("SECRET", json.dumps(self.rows))
