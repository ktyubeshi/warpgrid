"""Probe repeated one-line C++ edits and replay the final request on a fresh server.

    python3 tools/mg_wave17_edits.py --model MODEL --dflash2 DRAFT --out edits.jsonl \
        --steps 32 --lines 192 --short-tiles --append-tiles --partial-tiles

A plan uses the canonical replies. A measured session keeps actual visible replies
in memory. No generated code is compiled, evaluated or written to the log.
Use --grow-to 16384 or --grow-to 131072 with room for the edits to exercise
the same workload after a conversation in the same server slot.
--reference FILE compares every request to a completed independent run and skips
the cold process. A different probe binary requires --reference-sha256 SHA256
of FILE. A digest checks file integrity. These logs cannot attest weight files.

--fresh-each keeps the actual pre-template requests and first FP32 logits in
memory. After the warm process exits, it sends each request to its own new
probe. The numerical comparison covers the entire vocabulary for the first
next-token prediction only. Generated IDs and both response channels are
compared by digest for the whole reply. Dynamic weights, fixed K7, no history.
"""
from dataclasses import dataclass
import hashlib
import json
import math
import random
import re
import resource
import sys

if __package__:
    from .mg_wave17_edit_reference import ArchivedReference
    from . import mg_wave17_session as session
    from . import mg_wave17_cache as cache, mg_wave17_long as long, mg_wave17_server as server
else:
    from mg_wave17_edit_reference import ArchivedReference
    import mg_wave17_session as session
    import mg_wave17_cache as cache, mg_wave17_long as long, mg_wave17_server as server


@dataclass(frozen=True)
class Fix:
    op: str
    value: int

    @property
    def answer(self):
        return f"int adjust_offset(int x) {{ return x {self.op} {self.value}; }}"

    def score(self, text):
        """Only the specified function is accepted. Whitespace and line count are separate."""
        pattern = (r"int\s+adjust_offset\s*\(\s*int\s+x\s*\)\s*\{\s*return\s+x\s*"
                   + re.escape(self.op) + r"\s*" + str(self.value) + r"\s*;\s*\}")
        visible = text.strip()
        return dict(code_correct=re.fullmatch(pattern, visible) is not None,
                    code_exact=visible == self.answer, one_line=len(visible.splitlines()) == 1)


def exchange(args, encode, visit, *, prefix=None):
    # Keep the sample size fixed for a given step count. It affects the seeded sequence.
    values = iter(random.Random(args.seed).sample(range(100, 1000), args.steps + 3))
    initial = ("This file holds independent C++ helpers. We will fix adjust_offset in small steps.\n"
               "```cpp\n" + Fix("+", next(values)).answer + "\n" +
               "".join(f"int entry_{i:03}(int x) {{ return x + {(args.seed+i*33)%791+100}; }}\n"
                       for i in range(args.lines)) + "```\n")
    history, previous = [], ()
    if prefix is not None:
        turn, reply = prefix
        if not reply.strip():
            raise ValueError("missing visible history at the handoff")
        history = turn.body["messages"] + [dict(role="assistant", content=reply)]
        previous = turn.ids
    for step in range(1, args.steps + 1):
        fix = Fix(("+", "-", "^")[(step - 1) // 3 % 3], next(values))
        text = ((initial if step == 1 else "") +
                f"Update adjust_offset. The complete return expression must now be x {fix.op} {fix.value}. "
                "Keep its signature. Reply only with the entire updated one-line function, without markdown.")
        body = dict(model="Muse-Glimmer-1.5", messages=history + [cache.user(text)], temperature=0,
                    max_tokens=args.tokens, stream=True, reasoning_effort="low")
        turn = cache.Turn(body, encode(body))
        n, lcp = len(turn.ids), cache.common(previous, turn.ids)
        if n <= lcp or lcp != len(previous):
            raise ValueError("chat template did not extend the previous prompt")
        if n + args.tokens > args.max_seq_len:
            raise ValueError("edit and reserved output exceed context")
        visible = visit(step, turn, fix, lcp)
        if not visible.strip():
            raise ValueError("missing visible assistant answer")
        history = body["messages"] + [dict(role="assistant", content=visible)]
        previous = turn.ids
    return turn, fix


MATCH = ("ids_match", "logits_match", "argmax_match", "response_match")


def _without_argmax(row):
    # The first argmax is a token ID. Publish only its comparison in this mode.
    return dict(row, logits={k: v for k, v in row["logits"].items() if k != "argmax"})


def run(args, emit):
    vocab, geo = long.layout(args)
    run_plan = dict(
         phase="plan", planned_only=args.plan, grow_to=args.length, steps=args.steps, lines=args.lines, seed=args.seed,
         tokens=args.tokens, k=args.draft_k if args.dflash2 else None, context=args.max_seq_len,
         chunk=args.max_chunk, layers_per_command=args.layers_per_command, inplace_reuse=args.inplace_reuse,
         short_tiles=args.short_tiles, append_tiles=args.append_tiles, partial_tiles=args.partial_tiles,
         fine_append=args.fine_append, first_append=args.first_append,
         **({"fine_edit": True} if args.fine_edit else {}),
         direct32_append=args.direct32_append, direct64_append=args.direct64_append,
         resident_tiles=args.resident_tiles, resident_bf16=args.resident_bf16, prepack=args.prepack,
         target_config_sha256=server.sha(args.model / "config.json"),
         draft_config_sha256=server.sha(args.dflash2 / "config.json") if args.dflash2 else None,
         tokenizer_sha256=server.sha(args.model / "tokenizer.json"))

    fresh_each = getattr(args, "fresh_each", False)
    pending = []
    start = None
    if fresh_each:
        run_plan.update(fresh_each=True, first_logits_vocab=vocab)

    try:
        archived = ArchivedReference(args, run_plan, vocab, geo) if getattr(args, "reference", None) else None
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError):
        raise ValueError("missing or malformed archived evidence") from None
    if archived:
        run_plan.update(reference_sha256=archived.digest, reference_binary_sha256=archived.source, new_cold_run=False)
    emit(**run_plan)

    def measured(**row):
        nonlocal start
        if archived:
            archived.check(row)
        if fresh_each:
            if row["phase"] == "server":
                if start is not None or row["configured_k"] != args.draft_k:
                    raise ValueError("unexpected warm server or K")
                start = row
            elif row["phase"] == "edit":
                row = _without_argmax(row)
        emit(**row)

    def grow(send=None):
        if not args.length:
            return None

        def record(phase, **row):
            measured(phase="history_" + phase, **row)

        if send is None:
            def preview(phase, step, turn, answer):
                record(phase, step=step, prompt_count=len(turn.ids), prompt_sha256=turn.digest)
                return ",".join(answer)

            turn, answer, places = session.walk(args, encode, preview)
            record("geometry", positions=places)
            return turn, ",".join(answer)
        history = session.measure_history(args, encode, record, geo, send)
        record("geometry", positions=history.positions, requests=history.requests,
               correct=history.correct, stopped=history.stopped)
        if history.requests != history.correct or history.requests != history.stopped:
            raise ValueError("incomplete or incorrect history before the edits")
        return history.final, history.visible

    def plan(step, turn, fix, lcp):
        n = len(turn.ids)
        emit(phase="input", step=step, prompt_count=n, prompt_sha256=turn.digest,
             lcp=lcp, growth=n-lcp, ending=n % args.max_chunk)
        return fix.answer

    def request(dispatch, turn, fix):
        if fresh_each:
            digest = server.digest(turn.body)
        row, values, content = dispatch(turn, None)
        if fresh_each:
            if (row["prompt_sha256"] != turn.digest or row["prompt_count"] != len(turn.ids)
                    or row["content_sha256"] != hashlib.sha256(content.encode()).hexdigest()
                    or digest != server.digest(turn.body) or row["id_range_valid"] is not True
                    or values is None or len(values) != vocab or row["logits"]["count"] != vocab
                    or row["logits"]["finite"] != 1 or not 0 <= row["logits"]["argmax"] < vocab):
                raise ValueError("incomplete edit evidence or changed request")
            row["request_sha256"] = digest
        if not (row["visible_ms"] is not None and math.isfinite(row["elapsed_ms"])
                and 0 < row["visible_ms"] <= row["elapsed_ms"]):
            raise ValueError("missing visible reply or invalid stream timing")
        row.update(fix.score(content))
        return row, values, content

    def replay_each():
        if len(pending) != args.steps or start is None:
            raise ValueError("incomplete warm session")
        results = []
        valid = True
        for step, (turn, fix, warm, values) in enumerate(pending, 1):
            started = False

            def startup(phase, **state):
                nonlocal started
                if started or phase != "fresh_server" or dict(phase="server", **state) != start:
                    raise ValueError("fresh probe differs from warm probe")
                started = True
                emit(phase=phase, step=step, **state)

            if server.digest(turn.body) != warm["request_sha256"]:
                raise ValueError("saved edit changed before fresh replay")
            with long.measured(args, startup, vocab, geo, label="fresh_server") as replay:
                if not started:
                    raise ValueError("missing fresh probe startup")
                cold, cold_values, _ = request(replay, turn, fix)
            empty = dict(req=1, slot=0, source="none", reason="cold", lcp=0, hit=0,
                         committed=0, hwm=0, ds_start=-1, ds_end=0)
            if (cold["req"] != 1 or cold["slot"] or cold["cache"] != empty or cold["lcp"]
                    or cold["source"] != "none" or cold["reason"] != "cold"
                    or cold["prefill_cut"] or cold["recomputed"] != len(turn.ids)):
                raise ValueError("fresh replay did not start from empty state")
            same = cache.compare(warm, cold, values, cold_values)
            if same["relative_l2"] is None or not all(math.isfinite(same[k]) for k in ("max_abs", "relative_l2")):
                raise ValueError("undefined logits error")
            valid = valid and cold["code_correct"] and cold["one_line"] and cold["finish"] == "stop"
            emit(phase="fresh", step=step, comparison=same, **_without_argmax(cold))
            results.append(same)
        return dict(fresh_checked=len(results),
                    **{k: all(r[k] is True for r in results) for k in MATCH},
                    **{k: max(r[k] for r in results) for k in ("max_abs", "relative_l2")}), valid

    correct = exact = one_line = stopped = 0
    last = last_values = None

    def edit(step, turn, fix, lcp):
        nonlocal correct, exact, one_line, stopped, last, last_values
        last, last_values, content = request(send, turn, fix)
        n = len(turn.ids)
        hit = geo.append_hit(lcp, n) if lcp else 0
        measured(phase="edit", step=step, growth=n-lcp, shared_recomputed=lcp-last["cached"],
                 expected_hit=hit, **last)
        if last["lcp"] != lcp or last["cached"] != hit:
            raise ValueError("unexpected prefix or reuse boundary")
        if fresh_each:
            if last["req"] != step:
                raise ValueError("unexpected warm request order")
            pending.append((turn, fix, last, last_values))
        correct += last["code_correct"]
        exact += last["code_exact"]
        one_line += last["one_line"]
        stopped += last["finish"] == "stop"
        return content

    with cache.tokenizer(args) as encode:
        if args.plan:
            exchange(args, encode, plan, prefix=grow())
            return
        with server.exclusive():
            server.check_idle()
            with long.measured(args, measured, vocab, geo, growing=True) as dispatch:
                def send(turn, expected):
                    if archived:
                        archived.before(turn)
                    return dispatch(turn, expected)

                final, fix = exchange(args, encode, edit, prefix=grow(send))
            if fresh_each:
                same, reference_valid = replay_each()
            elif archived:
                if archived.events:
                    raise ValueError("incomplete archived comparison")
                ref, last_values, ref_values = archived.cold, None, None
            else:
                with long.measured(args, emit, vocab, geo, label="reference_server") as replay:
                    ref, ref_values, _ = request(replay, final, fix)
                    emit(phase="reference", **ref)
    if fresh_each:
        answer_ok = reference_valid
    else:
        same = cache.compare(last, ref, last_values, ref_values)
        reference_valid = ref["code_correct"]
        answer_ok = reference_valid and ref["one_line"] and ref["finish"] == "stop"
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    emit(phase="summary", checked=args.steps, correct=correct, exact=exact, one_line=one_line,
         max_child_rss_bytes=usage.ru_maxrss if sys.platform == "darwin" else None,
         stopped=stopped, reference_valid=reference_valid, **same,
         **({"archived_requests": archived.count, "new_cold_run": False} if archived else {}))
    if not all(same[k] is True for k in MATCH) or (fresh_each and (same["max_abs"] or same["relative_l2"])):
        raise ValueError("edit differs from fresh replay" if fresh_each else "final edit differs from fresh replay")
    if correct != args.steps or one_line != args.steps or stopped != args.steps or not answer_ok:
        raise ValueError("incorrect code, line count or stop reason")


def main(argv=None):
    args = long.options(argv, edits=True)
    with args.out.open("x", encoding="utf8") as log:
        def emit(**data):
            print(json.dumps(data, allow_nan=False), file=log, flush=True)
            print(data["phase"], *(data.get(k, "-") for k in
                  ("step", "prompt_count", "cached", "visible_ms", "code_correct")), flush=True)
        run(args, emit)


if __name__ == "__main__":
    main()
