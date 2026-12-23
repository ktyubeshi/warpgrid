"""Probe repeated one-line C++ edits and replay the final request on a fresh server.

    python3 tools/mg_wave17_edits.py --model MODEL --dflash2 DRAFT --out edits.jsonl \
        --steps 32 --lines 192 --short-tiles --append-tiles --partial-tiles

A plan uses the canonical replies. A measured session keeps actual visible replies
in memory. No generated code is compiled, evaluated or written to the log.
Use --grow-to 16384 or --grow-to 131072 with room for the edits to exercise
the same workload after a conversation in the same server slot.
"""
from dataclasses import dataclass
import json
import math
import random
import re
import resource
import sys

if __package__:
    from . import mg_wave17_session as session
    from . import mg_wave17_cache as cache, mg_wave17_long as long, mg_wave17_server as server
else:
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


def run(args, emit):
    vocab, geo = long.layout(args)
    emit(phase="plan", planned_only=args.plan, grow_to=args.length, steps=args.steps, lines=args.lines, seed=args.seed,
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

    def grow(send=None):
        if not args.length:
            return None

        def record(phase, **row):
            emit(phase="history_" + phase, **row)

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
        row, values, content = dispatch(turn, None)
        if not (row["visible_ms"] is not None and math.isfinite(row["elapsed_ms"])
                and 0 < row["visible_ms"] <= row["elapsed_ms"]):
            raise ValueError("missing visible reply or invalid stream timing")
        row.update(fix.score(content))
        return row, values, content

    correct = exact = one_line = stopped = 0
    last = last_values = None

    def edit(step, turn, fix, lcp):
        nonlocal correct, exact, one_line, stopped, last, last_values
        last, last_values, content = request(send, turn, fix)
        n = len(turn.ids)
        hit = geo.append_hit(lcp, n) if lcp else 0
        emit(phase="edit", step=step, growth=n-lcp, shared_recomputed=lcp-last["cached"],
             expected_hit=hit, **last)
        if last["lcp"] != lcp or last["cached"] != hit:
            raise ValueError("unexpected prefix or reuse boundary")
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
            with long.measured(args, emit, vocab, geo, growing=True) as send:
                final, fix = exchange(args, encode, edit, prefix=grow(send))
            with long.measured(args, emit, vocab, geo, label="reference_server") as replay:
                ref, ref_values, _ = request(replay, final, fix)
                emit(phase="reference", **ref)
    same = cache.compare(last, ref, last_values, ref_values)
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    emit(phase="summary", checked=args.steps, correct=correct, exact=exact, one_line=one_line,
         max_child_rss_bytes=usage.ru_maxrss if sys.platform == "darwin" else None,
         stopped=stopped, reference_valid=ref["code_correct"], **same)
    if not all(same[k] is True for k in ("ids_match", "logits_match", "argmax_match", "response_match")):
        raise ValueError("final edit differs from fresh replay")
    if (correct != args.steps or one_line != args.steps or stopped != args.steps or
            not ref["code_correct"] or not ref["one_line"] or ref["finish"] != "stop"):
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
