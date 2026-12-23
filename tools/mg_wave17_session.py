"""Grow an editing conversation in one slot, retaining only visible assistant replies."""
from typing import NamedTuple
import json
import random
import resource
import sys

if __package__:
    from . import mg_wave17_cache as cache, mg_wave17_long as long, mg_wave17_server as server
else:
    import mg_wave17_cache as cache, mg_wave17_long as long, mg_wave17_server as server


# Net prompt growth including template and the previous visible reply.
DELTAS = (3072, 768, 1536, 4096, 512, 2560, 1408, 2432)


def replace(encode, turn, index, key, old, new):
    """Edit one definition, keeping subsequent messages and their answers intact."""
    messages = turn.body["messages"].copy()
    msg = messages[index]
    definition = f"{key} = {old};"
    if msg["role"] != "user" or msg["content"].count(definition) != 1:
        raise ValueError("ambiguous edit")
    messages[index] = cache.user(msg["content"].replace(definition, f"{key} = {new};"))
    body = dict(turn.body, messages=messages)
    return cache.Turn(body, encode(body))


def positions(encode, turn, values):
    places = []
    text = "\n".join(m["content"] for m in turn.body["messages"])
    for name, value in zip(long.NAMES, values):
        key = name + "_key"
        if text.count(value) != 1:
            raise ValueError("retrieval value absent or leaked in history")
        index, = (i for i, m in enumerate(turn.body["messages"]) if f"{key} = {value};" in m["content"])
        altered = ("1" if value[0] != "1" else "9") + value[1:]
        places.append(cache.common(turn.ids, replace(encode, turn, index, key, value, altered).ids))
    n = len(turn.ids)
    if not 0 < places[0] < 512 or abs(places[1]-n//2) > 512 or not n-256 < places[2] < n:
        raise ValueError("wrong retrieval positions")
    return places


def walk(args, encode, visit):
    """Replay edited branches in place. Only the accepted branch enters the next turn."""
    history = []
    seen = 0
    half = args.length // 2
    cycles, remainder = divmod(args.length, sum(DELTAS))
    if not cycles or remainder:
        raise ValueError("incomplete editing cycle")
    values = iter(map(str, random.Random(args.seed).sample(range(10000, 100000), 4+12*cycles)))
    north, central, south = next(values), next(values), next(values)

    def prompt(text):
        body = dict(model="Muse-Glimmer-1.5", messages=history+[cache.user(text)], temperature=0,
                    max_tokens=args.tokens, stream=True, reasoning_effort="low")
        return cache.Turn(body, encode(body))

    for step, delta in enumerate(DELTAS * cycles, 1):
        n = seen + delta
        last = n == args.length
        key = f"revision_{step:03}"
        answer = [next(values)]
        prefix = f"C++ patch {step}.\n```cpp\n"
        if step == 1:
            prefix += f"constexpr int north_key = {north};\n"
        suffix = f"constexpr int {key} = {answer[0]};\n"
        if step % 8 == 4:
            audit, old = f"audit_{step:03}", next(values)
            suffix += f"constexpr int {audit} = {old};\n"
        if step % 8 == 7:
            key, answer = audit, [old]
        if last:
            key, answer = "south_key", [north, central, south]
            suffix += f"constexpr int south_key = {south};\n"
            question = ("Read all patches in this conversation. Return the decimal values of north_key, "
                        "central_key, south_key in that order. Output only three numbers separated by commas.")
        else:
            question = f"Read the patches so far. Output only the decimal value of {key}."
        suffix += "```\n" + question

        def patch(count, extra=0):
            lines = [f"unsigned f_{step:03}_{i:03}(unsigned x) {{ return x + {(i*317+step)%899+100}u; }}\n"
                     for i in range(count)]
            if seen <= half < n:
                lines.insert((half-seen)//width, f"constexpr int central_key = {central};\n")
            return prefix + "".join(lines) + "//" + " blue"*extra + "\n" + suffix

        # Calibrate once on the first turn, then verify every complete template.
        if step == 1:
            width = len(prompt(patch(1)).ids) - len(prompt(patch(0)).ids)
            if width < 1:
                raise ValueError("unexpected tokenizer width")
        count, extra = divmod(n-len(prompt(patch(0)).ids), width)
        turn = prompt(patch(count, extra))
        if count < 1 or len(turn.ids) != n:
            raise ValueError("unexpected patch length")
        visible = visit("append" if seen else "first", step, turn, answer)
        if step % 8 in (7, 0):
            # An audit value three turns back was not requested in its original turn.
            # No obsolete answer is retained when that definition is replaced.
            rewind = step % 8 == 7
            changed = answer[:-1]+[next(values)]
            new = replace(encode, turn, -7 if rewind else -1, key, answer[-1], changed[-1])
            distance = n - cache.common(turn.ids, new.ids)
            if len(new.ids) != n or not (4096 < distance < 6144 if rewind else 0 < distance < 256):
                raise ValueError("unexpected edit position")
            turn, answer = new, changed
            visible = visit("rewind" if rewind else "edit", step, turn, answer)
            if not rewind:
                visible = visit("repeat", step, turn, answer)
        if not visible.strip():
            raise ValueError("missing visible assistant reply")
        history = turn.body["messages"] + [dict(role="assistant", content=visible)]
        seen = n
    return turn, answer, positions(encode, turn, answer)


class History(NamedTuple):
    final: cache.Turn
    expected: list
    positions: list
    visible: str
    edit: dict
    edit_values: object
    requests: int
    correct: int
    stopped: int


def measure_history(args, encode, emit, geo, send):
    """Grow a real conversation in an already open slot, leaving its reply available."""
    checked = correct = stopped = 0
    last_visible = ""
    edited = edited_values = None

    def visit(phase, step, turn, answer):
        nonlocal checked, correct, stopped, edited, edited_values, last_visible
        row, values, visible = send(turn, answer)
        n, lcp, hit = row["prompt_count"], row["lcp"], row["cached"]
        row.update(changed_suffix=n-lcp, shared_recomputed=lcp-hit)
        if phase == "append":
            if n-row["prompt_length_delta"] != lcp:
                raise ValueError("chat template changed a previous prompt")
            row["expected_hit"] = geo.append_hit(lcp, n)
        if phase in ("edit", "rewind"):
            row["expected_hit"] = long.expected_edit_hit(n, lcp, geo)
        if phase == "edit":
            edited, edited_values = row, values
        if phase == "repeat":
            row["replay"] = cache.compare_outputs(row, edited)
        emit(phase=phase, step=step, **row)
        if phase == "repeat" and (hit != n or not all(row["replay"].values())):
            raise ValueError("edited reply or replay mismatch")
        if row.get("expected_hit", hit) != hit:
            raise ValueError("unexpected edit or append alignment or retention")
        correct += int(row["exact_format"])
        checked += 1
        stopped += row["finish"] == "stop"
        last_visible = visible
        return visible

    final, expected, places = walk(args, encode, visit)
    return History(final, expected, places, last_visible, edited, edited_values, checked, correct, stopped)


def run(args, emit):
    vocab, geo = long.layout(args)
    emit(phase="plan", length=args.length, context=args.max_seq_len, deltas=DELTAS, seed=args.seed,
         chunk=args.max_chunk, max_tokens=args.tokens, inplace_reuse=args.inplace_reuse,
         layers_per_command=args.layers_per_command, planned_only=args.plan, short_tiles=args.short_tiles,
         append_tiles=args.append_tiles, partial_tiles=args.partial_tiles,
         fine_append=args.fine_append, first_append=args.first_append,
         **({"fine_edit": True} if args.fine_edit else {}),
         direct32_append=args.direct32_append, direct64_append=args.direct64_append,
         resident_tiles=args.resident_tiles, resident_bf16=args.resident_bf16, prepack=args.prepack,
         k=args.draft_k if args.dflash2 else None, tokenizer_sha256=server.sha(args.model / "tokenizer.json"),
         target_config_sha256=server.sha(args.model / "config.json"),
         draft_config_sha256=server.sha(args.dflash2 / "config.json") if args.dflash2 else None)

    def preview(phase, step, turn, answer):
        emit(phase=phase, step=step, prompt_count=len(turn.ids), prompt_sha256=turn.digest)
        return ",".join(answer)

    if args.plan:
        with cache.tokenizer(args) as encode:
            _, _, places = walk(args, encode, preview)
        emit(phase="geometry", positions=places)
        return
    with server.exclusive(), cache.tokenizer(args) as encode:
        server.check_idle()
        with long.measured(args, emit, vocab, geo, growing=True) as send:
            history = measure_history(args, encode, emit, geo, send)
        emit(phase="geometry", positions=history.positions)
        # Reuse the *actual* final request, including the original visible replies.
        # The comparison is against the edit, not against its zero-prefill replay.
        with long.measured(args, emit, vocab, geo, label="reference_server") as send:
            fresh, fresh_values, _ = send(history.final, history.expected)
            emit(phase="reference", **fresh)
        same = cache.compare(history.edit, fresh, history.edit_values, fresh_values)
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        emit(phase="summary", session_requests=history.requests, session_exact=history.correct, fresh_exact=fresh["exact_format"],
             max_child_rss_bytes=usage.ru_maxrss if sys.platform == "darwin" else None, **same)
        if not all(same[k] is True for k in ("response_match", "ids_match", "argmax_match", "logits_match")):
            raise ValueError("session differs from fresh final history")
        if history.requests != history.correct or not fresh["exact_format"]:
            raise ValueError("one or more retrieval or answer format errors")


def main(argv=None):
    args = long.options(argv, session=True)
    with args.out.open("x", encoding="utf8") as log:
        def emit(**data):
            print(json.dumps(data, allow_nan=False), file=log, flush=True)
            print(data["phase"], *(data.get(k, "-") for k in
                  ("step", "prompt_count", "cached", "visible_ms", "exact_format")), flush=True)
        run(args, emit)


if __name__ == "__main__":
    main()
