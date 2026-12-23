"""Serial Muse Glimmer INT4 tree verification and independent K=7 timing pairs.

Use a new private --out each time. Raw prompts, dumps and diagnostic traces stay
inside it. --trace checks every tree against mg_tree_replay and disables speed
claims. Run without --trace for timing. Plain and chained K=7 are always
controls. --baseline-binary adds the previous plain and K=7 builds.
--canonical-gqa and --eight-row apply to current K=7 draft variants including
the chain control. Both leave plain and previous binaries unchanged and exclude
N=15. --pair-eight-row adds the same drafts with EIGHT_ROW unset and checks
matching work. With --trace it also audits the complete dispatch sequence for
each M=8 round. Timing runs check enablement and report off/on time ratios.
Pair tree7-single or tree15-single with its matching -gpu control to audit
the device walk, committed path and reduction in command buffer waits.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import re
from statistics import median
import struct
import subprocess
import time

if __package__:
    from . import mg_tree_replay as oracle
    from .mg_wave9 import prompt
    from .mg_wave14 import audit as audit_chain, count, read, require
    from .mg_wave15_input import digest
    from .mg_wave17_cache import tokenizer
    from .mg_wave17_inputs import VALIDATION
    from .mg_wave17_server import check_idle, exclusive, sha, thermal
else:
    import mg_tree_replay as oracle
    from mg_wave9 import prompt
    from mg_wave14 import audit as audit_chain, count, read, require
    from mg_wave15_input import digest
    from mg_wave17_cache import tokenizer
    from mg_wave17_inputs import VALIDATION
    from mg_wave17_server import check_idle, exclusive, sha, thermal

MODES = {"plain": ("off", 7), "chain7": ("off", 7), "chain7-split": ("split", 7),
         "tree7-cpu": ("cpu", 7), "tree7-gpu": ("gpu", 7),
         "tree15-cpu": ("cpu", 15), "tree15-gpu": ("gpu", 15)}
WALK_CONTROLS = {"tree7-single": "tree7-gpu", "tree15-single": "tree15-gpu"}
MODES.update({name: MODES[base] for name, base in WALK_CONTROLS.items()})
SOURCES = {"off": "df2_chained", "split": "df2_split", "cpu": "tree_cpu", "gpu": "tree_gpu"}
SMOKE = ("copy", "edit", "json", "ja", "story")
HOLDOUT = {
    "code-intervals": "Python. Implement subtract_ranges(base, holes) for half-open integer intervals. Merge overlaps and test nested ranges.",
    "code-lru": "C++. Write a thread-safe LRU cache with fixed capacity, update, eviction and a short use example.",
    "code-split": "Rust. Implement an iterator that splits a byte sequence at unescaped commas. Include tests for double escapes.",
    "code-merge": "Go. Merge sorted channels of timestamped events. Use a heap and cancel cleanly when the context expires.",
    "code-window": "TypeScript. Complete a moving median class with insert and expire. Include duplicate keys and example usage.",
    "code-trie": "Java. Build a case-insensitive autocomplete trie with a deterministic limit per query. Include an example.",
    "code-parse": "Python. Complete parse_duration(text) supporting days, hours and fractions of seconds. Reject out-of-order units.",
    "code-format": "JavaScript. Implement round-trip parsing and formatting for CSV records including embedded newlines and quotes.",
    "code-fix": "Correct this Python function and test arbitrary negative offsets and empty input.\n\ndef rotate(xs,n):\n    return xs[n:] + xs[:n]",
    "code-diff": "Convert the following Ruby code to avoid changing inputs. Return a unified diff and tests.\n\ndef merge(a,b)\n  a.merge!(b)\nend",
}
CODE = "code-long"
TOOL = "tool-json"
PREFIX_CASES = {"prefix-8k": 8192, "prefix-32k": 32768}
CASES = (*SMOKE, *VALIDATION, CODE, TOOL, "8k", "32k", "128k", *HOLDOUT, *PREFIX_CASES)
PREFIX = "WARPGRID_MG_"
VOCAB = 202048
ERRORS = (ValueError, KeyError, TypeError, IndexError, OSError, OverflowError, subprocess.SubprocessError)


def text_for(case):
    if case in VALIDATION:
        return VALIDATION[case]
    if case in HOLDOUT:
        return HOLDOUT[case]
    if case == CODE:
        return ("Complete this event decoder. Add the inverse encoder, round-trip tests and error cases. "
                "Return only the revised source.\n\ndef decode(code):\n    match code:\n" +
                "".join(f"        case {i}: return 'event_{i:03d}'\n" for i in range(192)))
    if case == TOOL:
        return ("Write one JSON object with key calls containing mock weather tool responses for "
                "Oslo, Tokyo, Wellington, Pune, Rome and Cairo. Include id, city, temperatures, "
                "units, timestamp and optional notes for each. Use only fictional example data.")
    if case == "128k":
        return "".join(f"static const int block_{i:05d} = {17*i};\n" for i in range(9400)) + prompt("copy")
    return prompt(case)


def prefix_text(target, encode):
    """Retain the Wave 9 copy task. Calibrate the preceding code and a trailing comment."""
    task = prompt("copy")

    def build(rows, pad=0):
        source = "".join(f"static const int item_{i:04d} = {i*17};\n" for i in range(rows))
        return source + "//" + " blue"*pad + "\n" + task

    base = len(encode(build(0)))
    span = len(encode(build(64))) - base
    require(64 <= span < target-base, "unexpected token width")
    rows = 64*(target-base)//span
    for _ in range(8):
        missing = target-len(encode(build(rows)))
        if 0 <= missing < 64:
            return build(rows, missing)
        rows += 64*missing//span
    raise ValueError("could not calibrate code prefix")


def prepare(args):
    if not args.check_prompts and not any(k in PREFIX_CASES for k in args.cases):
        return {k: text_for(k) for k in args.cases}, {}
    texts, expected = {}, {}
    args.source_root = Path(__file__).resolve().parents[1]
    with tokenizer(args) as chat:
        def encode(text):
            # The exact single-user request constructed in Muse --bench.
            return chat(dict(messages=[dict(role="user", content=text)], reasoning_effort="low"))

        for key in args.cases:
            target = PREFIX_CASES.get(key)
            texts[key] = prefix_text(target, encode) if target else text_for(key)
            ids = encode(texts[key])
            require(not target or len(ids) == target, f"{key} wrong encoded length")
            require(len(ids)+args.tokens-1 <= args.max_seq_len, f"{key} exceeds context")
            expected[key] = dict(prompt_tokens=len(ids), prompt_sha256=digest(ids))
    return texts, expected


def configurations(args):
    require({"plain", "chain7"} <= set(args.variants), "include plain and chain7")
    require(len(args.variants) == len(set(args.variants)), "duplicate variant")
    canonical = getattr(args, "canonical_gqa", False)
    eight_row = getattr(args, "eight_row", False)
    pair_eight = getattr(args, "pair_eight_row", False)
    require(not pair_eight or eight_row, "--pair-eight-row requires --eight-row")
    require(not args.trace or pair_eight or any(MODES[n][0] != "off" for n in args.variants),
            "trace requires a live route or --pair-eight-row")
    require(not canonical or all(MODES[n][1] == 7 for n in args.variants),
            "--canonical-gqa does not support N=15")
    require(not eight_row or all(MODES[n][1] == 7 for n in args.variants),
            "--eight-row does not support N=15")
    for name, base in WALK_CONTROLS.items():
        require(name not in args.variants or base in args.variants, f"{name} requires {base}")
    result = {}
    for old, binary in [(False, args.binary), (True, args.baseline_binary)]:
        if binary is None:
            continue
        binary = binary.resolve()
        require(binary.is_file() and os.access(binary, os.X_OK), "binary is not executable")
        binary_sha = sha(binary)
        for name in (("plain", "chain7") if old else args.variants):
            mode, nodes = MODES[name]
            env = dict(OPT_PROFILE="m3_ultra", W8_ROUTE="off", PREFIX_SNAPS="0")
            trace = args.trace and mode != "off"
            if not old and name != "plain":
                if canonical:
                    env["CANONICAL_GQA"] = "1"
                if eight_row:
                    env["EIGHT_ROW"] = "1"
            if not old and not (args.default_off and mode == "off"):
                env.update(TREE_MODE=mode, TREE_NODES=str(nodes), TREE_TRACE=str(int(trace)))
            if name in WALK_CONTROLS:
                env["TREE_GPU_WALK"] = "1"
            result[("previous-" if old else "") + name] = dict(
                binary=binary, binary_sha=binary_sha, old=old, mode=mode, nodes=nodes,
                draft=0 if name == "plain" else 7, trace=trace,
                env={PREFIX+k: v for k, v in env.items()})
    for name, base in WALK_CONTROLS.items():
        if name in result:
            result[name]["walk"], result[base]["walk"] = True, False
    if pair_eight:
        for name, cfg in list(result.items()):
            if PREFIX+"EIGHT_ROW" in cfg["env"]:
                # Audit waits and trace hashes even on non-walk routes.
                cfg.setdefault("walk", False)
                if args.trace:
                    cfg["trace_diag"] = True  # both arms, including chain7 without a tree trace
                env = cfg["env"].copy()
                del env[PREFIX+"EIGHT_ROW"]
                result["off-"+name] = dict(cfg, env=env)
    return result


def check_walk_startup(lines, enabled):
    events = [s.strip() for s in lines if s.startswith("[mg-tree-gpu-walk]")]
    require(events == (["[mg-tree-gpu-walk] requested=1 enabled=1 reason=ok"] if enabled else []),
            "unexpected GPU walk startup")


def schedule(names, cases, pairs, seed):
    # Each (input, pair, variant) is a fresh process. Consecutive blocks use
    # reverse order, including the base, even with an odd number of variants.
    rng = random.Random(seed)
    serial = 0
    for base in range(0, pairs, 2):
        order = list(names)
        rng.shuffle(order)
        for offset, case in enumerate(cases):
            i = offset % len(order)
            direct = order[i:] + order[:i]
            for pair in range(base, min(base + 2, pairs)):
                for v in (direct if pair == base else reversed(direct)):
                    yield dict(run_id=f"r{serial:06d}", variant=v, case_id=case, pair_id=pair)
                    serial += 1


def positive(obj, key, zero=False):
    value = obj[key]
    require(type(value) in (float, int) and math.isfinite(value)
            and (value >= 0 if zero else value > 0), f"invalid {key}")
    return value


def valid_ids(ids):
    return isinstance(ids, list) and ids and all(type(i) is int and 0 <= i < VOCAB for i in ids)


def hash_object(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def startup(st, cfg, run, args, identities):
    f = st["flags"]
    require(st["run_id"] == run["run_id"] and st["variant"] == run["variant"]
            and st["binary_sha256"] == cfg["binary_sha"], "wrong startup identity")
    trace_ok = (f["trace_diag"] is cfg.get("trace_diag", False)
                if getattr(args, "pair_eight_row", False) else not f["trace_diag"])
    require("M3 Ultra" in st["gpu"] and st["metal_std"] == "metal4.0"
            and st["fallback_reason"] == "none" and trace_ok, "wrong host, trace or fallback")
    require(f["env"] == cfg["env"] and f["opt_profile_req"] == f["opt_profile"] == "m3_ultra"
            and f["quant_format"] == "int4" and f["prefix_snaps"] == "off"
            and f["prepack_eff"] == "off" and count(st, "resident_bf16_bytes") == 0,
            "wrong flags or weight route")
    require(f["w8_route_req"] == f["w8_route_eff"] == f["lookup_req"] == f["lookup_eff"] == "off",
            "unexpected history route")
    require(count(f, "max_slots") == 1 and count(f, "max_chunk") == args.chunk
            and count(f, "max_seq_len") == args.max_seq_len and count(f, "draft_k") == cfg["draft"]
            and f["dflash2_loaded"] is bool(cfg["draft"]), "wrong geometry or DF2")
    require(f["draft_k_requested"] == (cfg["draft"] or None)
            and (not cfg["draft"] or f["gpu_df2_verify"] == "chained")
            and all(f.get(key, "off") == "off" for key in
                    ("int4_three_row", "int4_three_row_heads", "int4_three_row_1sg")),
            "unexpected verifier override")
    # Earlier controls may omit this flag. An opt-in run requires the
    # current binary to report an explicit boolean, including for plain.
    opted_in = getattr(args, "canonical_gqa", False) and not cfg["old"]
    if opted_in or "canonical_gqa" in f:
        require(f.get("canonical_gqa") is (opted_in and bool(cfg["draft"])),
                "missing or inconsistent canonical_gqa")
    # Only explicit requests carry this startup field. A short tail may
    # legitimately use fewer rows even when the feature is enabled.
    requested = PREFIX+"EIGHT_ROW" in cfg["env"]
    if requested or "eight_row" in f:
        require(f.get("eight_row") is requested, "missing or inconsistent eight_row")
    require(f.get("tree_gpu_walk", False) is cfg.get("walk", False), "wrong GPU walk flag")
    scratch = 0
    if not cfg["old"] or "tree_eff" in f:
        live = cfg["mode"] != "off"
        require(f["tree_req"] == f["tree_eff"] == cfg["mode"]
                and f["tree_reason"] == ("ok" if live else "off")
                and f["tree_trace"] is cfg["trace"] and count(f, "tree_nodes") == cfg["nodes"],
                "tree selection mismatch")
        scratch = count(f, "tree_scratch_bytes")
        require((scratch > 0) == live and count(f, "target_verify_capacity") >= cfg["nodes"]+1,
                "bad tree allocation or capacity")
    for k in ("model_fingerprint", "tokenizer_revision", "model_revision",
              "assistant_fingerprint", "assistant_revision"):
        if k.startswith("assistant") and not cfg["draft"]:
            require(st[k] is None, "unexpected assistant")
        else:
            require(st[k] and identities.setdefault(k, st[k]) == st[k], f"inconsistent {k}")
    return dict(flags=f, tree_scratch_bytes=scratch, git_sha=st["git_sha"], dirty=st["dirty"],
                gpu=st["gpu"], metal_std=st["metal_std"], load_ms=positive(st, "load_ms", True),
                peak_bytes=count(st, "peak_bytes"))


def trace_round(t, r, mode, offset, prompt_len, gen, remaining, prefix):
    # Independent double-precision Top16 oracle. Split is a fixed chain,
    # including rows beyond a predicted EOS. Walk still honors every stop.
    levels, stops, anchor = t["levels"], t["stops"], gen[offset-1]
    require(count(t, "pos") == prompt_len+offset-1 and t.get("anchor", anchor) == anchor
            and t.get("remaining", remaining) == remaining, "trace prefix mismatch")
    require(isinstance(stops, list) and (not stops or valid_ids(stops))
            and anchor not in stops and len(levels) == 7, "bad trace stops or depth")
    oracle.validate(levels)
    require(all(valid_ids(x["ids"]) for x in levels), "Top16 ID outside vocabulary")
    if mode == "split":
        fixed = [anchor] + oracle.chain(levels)
        nodes = [oracle.Node(token, i-1, i, (1 << (i+1))-1, 0.0) for i, token in enumerate(fixed)]
    else:
        nodes = oracle.tree(anchor, levels, set(stops), r["tree_nodes"])
    targets, path, output = t["target"], t["path"], t["output"]
    require(len(t["nodes"]) == len(nodes) == len(targets) == r["verify_m"] and valid_ids(targets),
            "bad trace shape or target ID")
    canonical = []
    for i, (node, obj) in enumerate(zip(nodes, t["nodes"])):
        rank = levels[node.depth-1]["ids"].index(node.token) if i else -1
        expected = (node.token, node.parent, node.depth, node.ancestors)
        actual = tuple(obj[k] for k in ("token", "parent", "depth", "mask"))
        require(all(type(x) is int for x in actual) and actual == expected
                and (not i or count(obj, "rank") == rank),
                f"round {r['round_idx']} plan mismatch node {i} prefix {prefix}")
        canonical.append((*expected, rank))
    branches = sum(v >= 2 for v in Counter(n.parent for n in nodes[1:]).values())
    require(branches == r["tree_branches"] and max(n.depth for n in nodes) == r["tree_depth"],
            "bad tree geometry counters")
    require(valid_ids(output) and valid_ids(path) and len(output) == len(path) == r["emitted"]
            and output == gen[offset:offset+len(output)] and path == oracle.walk(nodes, output, set(stops), remaining)
            and [targets[i] for i in path] == output, "wrong walk or output")
    require(not any(tk in stops for tk in output[:-1])
            and (output[-1] in stops) == (r["stop_reason"] == "eos"), "wrong stop handling")
    timings = t.get("timings_ms", {})
    require(isinstance(timings, dict), "bad timings")
    for k in timings:
        positive(timings, k, True)
    return dict(prefix=prefix, pos=t["pos"], scores=hash_object(levels), plan=hash_object(canonical),
                targets=digest(targets), path=digest(path), edges=[canonical[i][-1] for i in path[1:]],
                noncontiguous=path != list(range(len(path))), timings_ms=timings)


def packed(ids):
    return struct.pack(f"<{len(ids)}i", *ids)


def walk_counts(enabled, diag, rounds, traces, scalar):
    # Infer work from validated commits, independently of the device counters.
    trees = [r for r in rounds if r["source"] == "tree_gpu"]
    staged = sum(r["stop"] == "none" for r in trees) if enabled else 0
    merged = int(enabled and scalar == 1 and bool(rounds) and rounds[-1]["source"] == "tree_gpu")
    counters = {k: count(diag, k) for k in
                ("wait_count", "tree_device_walks", "tree_deferred_commits", "tree_scalar_merges")}
    require(counters["tree_device_walks"] == (len(trees) if enabled else 0)
            and counters["tree_deferred_commits"] == staged
            and counters["tree_scalar_merges"] == merged
            and counters["wait_count"] >= 1 + len(rounds) + scalar + len(trees) - staged,
            "wrong GPU walk, deferred, scalar or wait count")
    for t in traces:
        deferred = enabled and rounds[t["round_idx"]]["stop"] == "none"
        require(t.get("gpu_walk", False) is enabled
                and t.get("assistant_deferred", None if enabled else False) is deferred, "wrong GPU walk trace")
    if traces:
        fields = ("round_idx", "pos", "levels", "nodes", "stops", "target", "path", "output")
        counters["tree_trace_sha256"] = hash_object([{k: t[k] for k in fields} for t in traces])
    return counters


def audit_trial(cfg, run, args, trial, group, dump, warmup):
    idx = count(trial, "trial_idx")
    diag, = [g for g in group if g["type"] == "diag"]
    rounds = [g for g in group if g["type"] == "spec_round"]
    traces = [g for g in group if g["type"] == "tree_trace"]
    uid = "{run_id}:{case_id}:p{pair_id}:{variant}:t".format(**run) + str(idx)
    require(trial["trial_uid"] == dump["trial_uid"] == diag["trial_uid"] == uid, "trial identity mismatch")
    ids, gen = dump["prompt_ids"], dump["gen_ids"]
    emitted, spec = count(trial, "emitted"), count(trial, "spec_rounds")
    require(valid_ids(ids) and valid_ids(gen) and len(ids) == count(trial, "prompt_tokens")
            and len(gen) == emitted + 1 <= args.tokens and count(trial, "first_token") == gen[0]
            and len(ids) + args.tokens - 1 <= args.max_seq_len
            and digest(ids) == dump["prompt_sha256"] == trial["prompt_sha256"]
            and digest(gen) == dump["output_sha256"] == trial["output_sha256"], "invalid token dump")
    require(trial["phase"] == "gen" and count(trial, "slots") == 1 and count(trial, "chunk") == args.chunk
            and count(trial, "cached_tokens") == 0 and trial["fallback_reason"] == "none"
            and (trial["stop_reason"] == "eos" or (trial["stop_reason"] == "length" and len(gen) == args.tokens)),
            "invalid trial settings or stop")
    wall, pre = positive(trial, "request_total_ms"), positive(trial, "ttft_ms")
    decode = positive(trial, "decode_ms", zero=not emitted)
    flush = positive(trial, "tail_flush_ms", True)
    require(wall * 1.00002 >= pre + decode + flush, "inconsistent timing")
    if not cfg["old"] or "warmup_ms" in trial:
        warmup.append(positive(trial, "warmup_ms", zero=not args.warmup))
        require(args.warmup or warmup[-1] == 0, "unexpected warmup")
    require(len(rounds) == spec and not count(diag, "w8_suffix_rounds") and not count(diag, "w8_df2_rounds"),
            "missing rounds or history route")
    trace_map = {count(t, "round_idx"): t for t in traces}
    require(len(trace_map) == len(traces), "duplicate tree trace")
    scalar = count(trial, "scalar_fallbacks")
    require(scalar <= 1 and (cfg["draft"] or (not spec and not scalar)), "unexpected speculation")
    mode = cfg["mode"]
    source, stats, observations = Counter(), [], []
    initial = hashlib.sha256(packed(ids))
    prefix = initial.copy()
    prefix.update(packed(gen[:1]))
    offset = 1
    for i, r in enumerate(rounds):
        remaining = args.tokens - offset
        k = min(cfg["draft"], remaining-1)
        live = mode != "off" and k == 7
        m = cfg["nodes"] + 1 if live else k+1
        n = count(r, "emitted")
        route = SOURCES[mode if live else "off"]
        require(count(r, "round_idx") == i and r["source"] == route and count(r, "planned_k") == min(7, args.max_seq_len - len(ids) - offset)
                and count(r, "draft_k") == k > 0 and count(r, "verify_k") == m-1
                and count(r, "verify_m") == m, f"round {i} wrong path or width")
        require(0 < n <= k+1 and n == count(r, "committed_inputs") and offset+n <= len(gen)
                and count(r, "accepted") <= k and r["stop_reason"] in ("eos", "length", "none"),
                f"round {i} invalid commit")
        expected_stop = trial["stop_reason"] if offset+n == len(gen) else "none"
        require(r["stop_reason"] == expected_stop, "wrong round finish")
        if not cfg["old"]:
            reason = "ok" if live else "off" if mode == "off" else "tail"
            require(r["tree_reason"] == reason, "unexpected tree fallback")
        depth = branches = 0
        if live:
            depth, branches = count(r, "tree_depth"), count(r, "tree_branches")
            require(count(r, "tree_nodes") == cfg["nodes"] and 1 <= depth <= k and 2*branches <= m-1
                    and (branches or depth == m-1) and (mode != "split" or not branches), "invalid tree geometry")
            require(count(r, "accepted_edges") == n-1 <= depth and count(r, "path_count") == n
                    and count(r, "kv_rows") == n, "path or KV accounting")
            if cfg["trace"]:
                require(i in trace_map, f"missing trace for round {i}")
                observations.append(trace_round(trace_map.pop(i), r, mode, offset, len(ids), gen,
                                                remaining, prefix.hexdigest()))
        else:
            require(r["accepted"] == n-1 or (r["stop_reason"] == "eos" and r["accepted"] == n),
                    "wrong chain acceptance")
        stats.append(dict(round_idx=i, pos=len(ids)+offset-1, requested=mode, source=route,
                          reason=r.get("tree_reason", "off"), draft=k, rows=m, depth=depth, branches=branches,
                          emitted=n, accepted=r["accepted"], committed_inputs=n, stop=r["stop_reason"],
                          wall_ms=positive(r, "wall_ms")))
        if live:
            stats[-1].update({key: r[key] for key in ("tree_nodes", "kv_rows", "accepted_edges", "path_count")})
            if getattr(args, "pair_eight_row", False):
                nonfirst = count(r, "tree_nonfirst")
                require(nonfirst < n, "wrong nonfirst count")
                if cfg["trace"]:
                    require(nonfirst == sum(rank != 0 for rank in observations[-1]["edges"]),
                            "nonfirst count differs from replay")
                stats[-1]["tree_nonfirst"] = nonfirst
        source[route] += 1
        prefix.update(packed(gen[offset:offset+n]))
        offset += n
    # The serial rounds lie inside decode. Allow for JSON rounding.
    require(math.fsum(r["wall_ms"] for r in stats) <= decode * 1.00002, "round clocks exceed decode")
    require(not trace_map, "unrequested or orphan tree trace")
    if cfg["draft"]:
        require(offset + scalar == len(gen) and (not scalar or offset == args.tokens-1), "unexplained output")
    require(count(diag, "light_df2_chained_calls") == source["df2_chained"], "chain counter mismatch")
    if not cfg["old"]:
        for key in ("split", "cpu", "gpu"):
            require(count(diag, f"tree_{key}_calls") == source[SOURCES[key]], f"{key} counter mismatch")
    if mode == "off":
        require(count(diag, "light_target_verify_calls") == 0, "unexpected separate verifier")
        if spec:
            # W14's accounting covers speculative rows only. A final scalar
            # step still contributes to full request throughput and parity.
            audit_chain(rounds, diag, dict(trial, emitted=emitted-scalar), "off", "df2")
    counters = walk_counts(cfg["walk"], diag, stats, traces, scalar) if "walk" in cfg else {}
    return dict(run, trial_idx=idx, prompt_tokens=len(ids), prompt_sha256=trial["prompt_sha256"],
                output_sha256=trial["output_sha256"], stop=trial["stop_reason"], emitted=emitted,
                generated=len(gen), ttft_ms=pre, decode_ms=decode, request_total_ms=wall,
                tail_flush_ms=flush, decode_tok_s=1000*emitted/decode if emitted else None,
                scalar=scalar, rounds=stats, observations=observations, _gen=gen, _prefix=initial, **counters)


# Five assistant gates and 52 target layers. The final down projection
# has no following layer to preload, so the last two markers are absent.
EIGHT_LAYER = ("[mg-eight-dispatch] qkvg", "[mg-eight-dispatch] o",
               "[mg-eight-norm] reduce=4", "[mg-eight-norm] preload",
               "[mg-eight-dispatch] gate", "[mg-eight-dispatch] down",
               "[mg-eight-norm] reduce=8", "[mg-eight-norm] preload")
EIGHT_ROUND = ("[mg-df2-eight-dispatch] gate",)*5 + (EIGHT_LAYER*52)[:-2]


def audit_dispatch(lines, cfg, paired, trials):
    eight = PREFIX+"EIGHT_ROW" in cfg["env"]
    trace = cfg.get("trace_diag", False)
    # Only measured trials set trace_dispatch. Warmups and narrow tails
    # contribute no markers. One file covers all repeats of the process.
    rounds = sum(r["rows"] == 8 for t in trials for r in t["rounds"]) if trace else 0
    require(not trace or (paired and rounds), "no paired M=8 rounds to trace")
    expected = rounds * len(EIGHT_ROUND) if eight else 0
    started, count, walk = False, 0, []
    tags = ("[mg-eight-", "[mg-df2-eight-")
    if paired:
        tags += ("[mg-head-eight",)
    for line in lines:
        s = line.strip()
        if paired:
            require(not re.search(r"MTLDebug.*error|CommandBufferError|shader validation error|"
                                  r"invalid buffer access|failed to encode", s, re.I), "Metal validation error")
            if s.startswith("[mg-tree-walk-round"):
                require(trace and cfg.get("walk"), "unexpected walk dispatch trace")
        if s.startswith("[mg-tree-gpu-walk]"):
            walk.append(s)
        if not (eight or paired) or not s.startswith(tags):
            continue
        if eight and not started:
            require(s == "[mg-eight-row] requested=1 enabled=1 reason=ok", "unexpected eight-row startup")
            started = True
        else:
            require(count < expected and s == EIGHT_ROUND[count % len(EIGHT_ROUND)],
                    f"unexpected eight-row marker at dispatch {count}")
            count += 1
    if paired or "walk" in cfg:
        check_walk_startup(walk, cfg.get("walk", False))
    require(started == eight and count == expected, f"incomplete eight-row trace ({count}/{expected})")
    return count


def audit_file(cfg, run, args, folder, identities):
    st, trials, rows = read(folder / "bench.jsonl")
    info = startup(st, cfg, run, args, identities)
    require([t["trial_idx"] for t in trials] == list(range(args.repeat)), "incomplete trials")
    for row in rows:
        if row["type"] == "startup":
            continue
        require(row["type"] in ("trial", "diag", "spec_round", "tree_trace")
                and count(row, "trial_idx") < args.repeat, "unexpected JSONL record")
        for k, v in run.items():
            if row["type"] != "tree_trace" or k in row:
                require(row[k] == v and type(row[k]) is type(v), "wrong run identity")
    result, warmup = [], []
    for i, trial in enumerate(trials):
        group = [r for r in rows if r.get("trial_idx") == i]
        name = "{run_id}_{case_id}_p{pair_id}_{variant}_t".format(**run) + str(i) + ".json"
        dump = json.loads((folder / "tokens" / name).read_text())
        result.append(audit_trial(cfg, run, args, trial, group, dump, warmup))
    require(len(set(warmup)) <= 1, "inconsistent batch warmup")
    info["warmup_ms"] = warmup[0] if warmup else None
    paired = getattr(args, "pair_eight_row", False)
    if paired or "walk" in cfg or PREFIX+"EIGHT_ROW" in cfg["env"]:
        with (folder/"run.log").open(errors="replace") as lines:
            observed = audit_dispatch(lines, cfg, paired, result)
        if cfg.get("trace_diag"):
            info["eight_dispatches"] = observed
    return result, info


def difference(row, ref):
    if row["output_sha256"] == ref["output_sha256"] and row["stop"] == ref["stop"]:
        return None
    i = next((j for j, (a, b) in enumerate(itertools.zip_longest(row["_gen"], ref["_gen"]))
              if a != b), min(row["generated"], ref["generated"]))
    h = row["_prefix"].copy()
    h.update(packed(row["_gen"][:i]))
    offset = 1
    for j, r in enumerate(row["rounds"]):
        if offset <= i < offset + r["emitted"]:
            break
        offset += r["emitted"]
    else:
        j = None
    return dict(index=i, input_pos=row["prompt_tokens"]+i-1, round_idx=j,
                prefix_sha256=h.hexdigest(), finish_only=row["output_sha256"] == ref["output_sha256"])


def compare(rows, names):
    def path(trial):
        return [{k: v for k, v in r.items() if k != "wall_ms"} for r in trial["rounds"]]

    def work(t):
        return dict(ids=t["_gen"], stop=t["stop"], scalar=t["scalar"], rounds=path(t),
                    trace=t.get("tree_trace_sha256"), waits=t["wait_count"])

    index = {(r["variant"], r["case_id"], r["pair_id"], r["trial_idx"]): r for r in rows}
    require(len(index) == len(rows), "duplicate trial")
    stable = {}
    for row in rows:
        name, case = row["variant"], row["case_id"]
        key = (case, row["pair_id"], row["trial_idx"])
        prompt = row["prompt_sha256"]
        require(stable.setdefault(case, prompt) == prompt, "prompt IDs changed")
        signature = row["output_sha256"], row["stop"]
        row["unstable"] = stable.setdefault((case, name), signature) != signature
        row["vs_plain"] = difference(row, index[("plain", *key)])
        row["vs_chain7"] = difference(row, index[("chain7", *key)])
        if "off-"+name in names:
            require(any(r["rows"] == 8 for r in row["rounds"]), f"{name} no M=8 round at {key}")
            current, control = work(row), work(index[("off-"+name, *key)])
            first = stable.setdefault(("eight", case, name), current)
            for field, value in current.items():
                require(value == control[field] == first[field], f"{name} eight-row {field} mismatch at {key}")
        if name in WALK_CONTROLS:
            base = index[(WALK_CONTROLS[name], *key)]
            require(difference(row, base) is None, f"{name} output differs from eager GPU at {key}")
            require(row["scalar"] == base["scalar"] and path(row) == path(base)
                    and row.get("tree_trace_sha256") == base.get("tree_trace_sha256"),
                    f"{name} path or trace differs from eager GPU at {key}")
            require(base["wait_count"] - row["wait_count"] == row["tree_deferred_commits"],
                    f"{name} wrong waits saved at {key}")
        if name.startswith("previous-"):
            row["off_regression"] = difference(row, index[(name[9:], *key)])
        if name.endswith("-gpu") and name[:-3]+"cpu" in names:
            cpu = index[(name[:-3]+"cpu", *key)]
            row["vs_cpu"] = difference(row, cpu)
            parent = {t["prefix"]: t for t in cpu["observations"]}
            common = [t for t in row["observations"] if t["prefix"] in parent]
            row["matched_prefixes"] = len(common)
            row["trace_differences"] = [
                dict(pos=t["pos"], prefix=t["prefix"], field=k)
                for t in common for k in ("scores", "plan", "targets", "path") if t[k] != parent[t["prefix"]][k]]
    for r in rows:
        del r["_gen"], r["_prefix"]


def speed(pairs_by_case, seed):
    """Equal weight per input. A draw samples fresh process pairs within each input."""
    if not pairs_by_case or not all(pairs_by_case):
        return None
    logs = [[math.log(r) for r in values] for values in pairs_by_case]
    mean = lambda xs: math.fsum(xs) / len(xs)
    result = dict(geomean=math.exp(mean([mean(group) for group in logs])),
                  inputs=len(logs), pairs=sum(map(len, logs)), ci95=None)
    if min(map(len, logs)) >= 10:
        rng = random.Random(seed)
        draws = sorted(math.exp(mean([mean(rng.choices(g, k=len(g))) for g in logs])) for _ in range(10000))
        result["ci95"] = [draws[249], draws[9749]]
    return result


def off_speeds(groups, name, args):
    # Compare like with like. Plain and chain can already differ on the
    # previous binary. A process contributes at most one ratio per metric.
    decode, cold = [], []
    for case in args.cases:
        rates, times = [], []
        old, new = groups[case, "previous-"+name], groups[case, name]
        if not any(t["unstable"] or t.get("off_regression") for t in old+new):
            for pair in range(args.pairs):
                prev, cur = [{r["trial_idx"]: r for r in g if r["pair_id"] == pair} for g in (old, new)]
                require(len(prev) == len(cur) == args.repeat, "incomplete off pair")
                if not args.warmup:
                    times.append(prev[0]["ttft_ms"]/cur[0]["ttft_ms"])
                if all(r["emitted"] for r in prev.values()):
                    rates.append(median(r["decode_tok_s"] for r in cur.values()) /
                                 median(r["decode_tok_s"] for r in prev.values()))
        decode.append(rates if len(rates) == args.pairs else [])
        cold.append(times if len(times) == args.pairs else [])
    return dict(decode_speed=speed(decode, args.seed), first_ttft_speed=speed(cold, args.seed))


def paired_comparison(groups, name, args, *, eight=False):
    """Equal weight per case, then per process pair. Trace runs only report counts."""
    base, cases = ("off-"+name if eight else WALK_CONTROLS[name]), {}
    measures = {"decode_speed": lambda t: t["decode_tok_s"],
                "decode_with_flush_speed": lambda t: t["decode_ms"] + t["tail_flush_ms"],
                "request_speed": lambda t: t["request_total_ms"]}
    if eight:
        del measures["decode_speed"]
    samples = defaultdict(list)
    for case in args.cases:
        control, candidate = groups[case, base], groups[case, name]
        waits = [sum(t["wait_count"] for t in data) for data in (control, candidate)]
        if eight:
            # Totals per arm; compare() already matched every individual round.
            n = sum(r["rows"] == 8 for t in candidate for r in t["rounds"])
            info = dict(off_waits=waits[0], on_waits=waits[1], m8_rounds=n, m8_rows=8*n)
        else:
            info = dict(eager_waits=waits[0], single_waits=waits[1])
            for key in ("tree_device_walks", "tree_deferred_commits", "tree_scalar_merges"):
                info[key] = sum(t[key] for t in candidate)
        cases[case] = info
        if args.trace:
            continue
        for key, measure in measures.items():
            ratios = []
            if all(t["emitted"] and not t["unstable"] for t in control+candidate):
                for pair in range(args.pairs):
                    a, b = [[t for t in data if t["pair_id"] == pair] for data in (control, candidate)]
                    require(len(a) == len(b) == args.repeat, "incomplete process pair")
                    left, right = median(map(measure, a)), median(map(measure, b))
                    ratios.append(right/left if key == "decode_speed" else left/right)
            samples[key].append(ratios)
            info[key] = speed([ratios], args.seed)
    return dict(control=base, cases=cases, **{k: speed(v, args.seed) for k, v in samples.items()})


def summarize(rows, configs, args):
    compare(rows, configs)
    groups = defaultdict(list)
    for row in rows:
        groups[row["case_id"], row["variant"]].append(row)
    report = dict(trace=args.trace, default="off", http_p95_ms=None, cases={}, aggregate={})
    for name, cfg in configs.items():
        exact, length_only = [], []
        used = branched = 0
        for case in args.cases:
            data = groups[case, name]
            require(len(data) == args.pairs * args.repeat, "incomplete process pairs")
            rounds = [s for t in data for s in t["rounds"]]
            traces = [x for t in data for x in t["observations"]]
            actual = [r for r in rounds if r["source"] == SOURCES[cfg["mode"]]]
            used += len(actual)
            branched += sum(r["branches"] > 0 for r in actual)
            eligible = [t for t in data if t["emitted"]]
            wall = sum(t["decode_ms"] for t in eligible)
            n = sum(t["emitted"] for t in eligible)
            scalar = sum(t["scalar"] for t in data)
            by_round = sum(r["wall_ms"] for r in actual)
            round_wall = sum(r["wall_ms"] for r in rounds)
            single = len(data)-len(eligible)
            req = sorted(t["request_total_ms"] for t in data)
            info = dict(trials=len(data), excluded_first_only=single, unstable=sum(t["unstable"] for t in data),
                        prompt_tokens=data[0]["prompt_tokens"], generated=sum(t["generated"] for t in data),
                        finish=dict(Counter(t["stop"] for t in data)), scalar=scalar,
                        dispatches=dict(Counter(t["source"] for t in rounds)),
                        reasons=dict(Counter(r["reason"] for r in rounds)), live=len(actual),
                        branched=sum(r["branches"] > 0 for r in actual),
                        actual_tree_fraction=(len(actual) / (len(rounds)+scalar)
                                              if cfg["mode"] in ("cpu", "gpu") and rounds else 0),
                        emitted_per_actual_round=sum(r["emitted"] for r in actual)/len(actual) if actual else None,
                        noncontiguous=sum(t["noncontiguous"] for t in traces),
                        trace_differences=sum(len(t.get("trace_differences", [])) for t in data))
            for key in ("vs_plain", "vs_chain7", "vs_cpu", "off_regression"):
                if key in data[0]:
                    diffs = [t[key] for t in data if t[key] is not None]
                    info[key] = dict(mismatches=len(diffs), first=diffs[0] if diffs else None)
            if args.trace:
                stages = defaultdict(list)
                for t in traces:
                    for stage, ms in t["timings_ms"].items():
                        stages[stage].append(ms)
                info["diagnostic_stage_ms"] = {k: dict(median=median(v), n=len(v)) for k, v in stages.items()}
            else:
                info.update(decode_tok_s=n*1000/wall if wall else None, ttft_ms=median(t["ttft_ms"] for t in data),
                            request_p95_ms=req[math.ceil(.95*len(req))-1], request_n=len(req),
                            all_round_tok_s=(1000*sum(r["emitted"] for r in rounds)/round_wall
                                             if round_wall else None),
                            actual_ms_per_round=by_round/len(actual) if actual else None,
                            actual_tok_s=1000*sum(t["emitted"] for t in actual)/by_round if by_round else None)
                ref = groups[case, "chain7"]
                ratios = []
                for pair in range(args.pairs):
                    a, b = [[r for r in group if r["pair_id"] == pair] for group in (ref, data)]
                    if (any(t["unstable"] for t in a+b)
                            or any(not u["emitted"] or (u["emitted"], u["stop"]) != (v["emitted"], v["stop"])
                                   for u, v in zip(a, b))):
                        continue
                    ratios.append(median(t["decode_tok_s"] for t in b) / median(t["decode_tok_s"] for t in a))
                complete = ratios if len(ratios) == args.pairs else []
                length_only.append(complete)
                exact.append(complete if not info["vs_chain7"]["mismatches"] else [])
                info.update(excluded_pairs=args.pairs-len(ratios), speed_vs_chain7=speed([exact[-1]], args.seed),
                            same_length_diagnostic=speed([complete], args.seed))
            report["cases"].setdefault(case, {})[name] = info
        report["aggregate"][name] = dict(used=used, branched=branched,
            speed_vs_chain7=speed(exact, args.seed), same_length_diagnostic=speed(length_only, args.seed))
    features = []
    if getattr(args, "canonical_gqa", False):
        report["canonical_gqa"] = True
        features.append("canonical")
    if getattr(args, "eight_row", False):
        report["eight_row"] = True
        features.append("eight_row")
    for name in configs.keys() & WALK_CONTROLS.keys():
        report["aggregate"][name]["vs_gpu"] = paired_comparison(groups, name, args)
    if getattr(args, "pair_eight_row", False):
        report["pair_eight_row"] = True
        for name in args.variants:
            if name != "plain":
                report["aggregate"][name]["vs_eight_row_off"] = paired_comparison(groups, name, args, eight=True)
    if not args.trace and "previous-plain" in configs:
        comparison = ("_".join(features) or "off") + "_vs_previous"
        report[comparison] = dict(
            distinct_binaries=configs["plain"]["binary_sha"] != configs["previous-plain"]["binary_sha"],
            default_off=args.default_off, plain=off_speeds(groups, "plain", args),
            chain7=off_speeds(groups, "chain7", args))
    report["issues"] = [
        f"{name}: requested route not exercised" for name, cfg in configs.items()
        if (cfg["draft"] and not report["aggregate"][name]["used"]) or
           (cfg["mode"] in ("cpu", "gpu") and not report["aggregate"][name]["branched"])]
    report["plain_exact"] = all(not t["unstable"] and t["vs_plain"] is None for t in rows)
    report["candidate_consistent"] = all(not (t["unstable"] or t.get("trace_differences")
        or t.get("off_regression") or t.get("vs_cpu")
        or (configs[t["variant"]]["draft"] and t["vs_chain7"])) for t in rows)
    return report


def local(cmd):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def state():
    # Captured at process boundaries, never inside a timed decode section.
    out = dict(load_1m=os.getloadavg()[0], thermal=thermal())
    if platform.system() == "Darwin":
        gpu = local(["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"])
        values = re.findall(r'"Device Utilization %"\s*=\s*(\d+)', gpu)
        power = local(["pmset", "-g", "batt"])
        out.update(gpu_active_pct=max(map(int, values)) if values else None,
                   power=next((s for s in ("AC Power", "Battery Power") if s in power), None),
                   memory_pressure=local(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]) or None)
    return out


def launch(args, cfg, run, folder):
    folder.mkdir(mode=0o700)
    cmd = [cfg["binary"], "--model", args.model, "--bench", "--max-slots", "1", "--max-chunk", str(args.chunk),
           "--max-seq-len", str(args.max_seq_len), "--bench-run-id", run["run_id"],
           "--bench-pair-id", str(run["pair_id"]), "--bench-case-id", run["case_id"],
           "--bench-variant", run["variant"], "--bench-repeats", str(args.repeat),
           "--bench-warmup", str(args.warmup), "--bench-tokens", str(args.tokens),
           "--prompt-file", args.out / (run["case_id"]+".txt"),
           "--bench-jsonl", folder / "bench.jsonl", "--bench-dump-tokens-dir", folder / "tokens"]
    if cfg["draft"]:
        cmd += ["--dflash2", args.assistant, "--draft-k", str(cfg["draft"])]
    if cfg.get("trace_diag"):
        cmd.append("--bench-trace-diag")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("WARPGRID_", "MTL_", "METAL_"))}
    env.update(cfg["env"])
    before = state()
    with (folder / "run.log").open("x") as log:
        start = time.monotonic()
        subprocess.run(cmd, check=True, stdout=log, stderr=log, env=env, timeout=args.timeout)
        elapsed = 1000*(time.monotonic() - start)
    return dict(before=before, after=state(), process_wall_ms=elapsed)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def collect(args):
    configs = configurations(args)
    require(args.model.is_dir() and args.assistant.is_dir(), "missing model or assistant")
    plan = list(schedule(list(configs), args.cases, args.pairs, args.seed))
    inputs, expected = prepare(args)
    manifest = dict(os=platform.platform(), xcode=local(["xcodebuild", "-version"]) or None,
                    build_flags=args.build_flags, program=sha(Path(__file__)), seed=args.seed,
                    rounds="diagnostic" if args.trace else "timed", draft_depth=args.draft_depth,
                    max_seq_len=args.max_seq_len, chunk=args.chunk, tokens=args.tokens, warmup=args.warmup,
                    repeat=args.repeat, pairs=args.pairs, cases={k: hash_object(v) for k, v in inputs.items()},
                    variants={n: {k: v for k, v in cfg.items() if k != "binary"} for n, cfg in configs.items()},
                    primary="equal-input geometric mean of paired decode tok/s vs chain7, identical IDs and finish",
                    processes=plan)
    if expected:
        manifest["encoded_prompts"] = expected
    if getattr(args, "pair_eight_row", False):
        manifest["primary"] = ("matched eight-row work and trace" if args.trace else
                               "same-route off/on request and decode+flush times, median per process")
    args.out.mkdir(mode=0o700, parents=True)
    save(args.out/"manifest.json", manifest)
    for name, text in inputs.items():
        (args.out/(name+".txt")).write_text(text, encoding="utf-8")
    results, identities = [], {}
    with (args.out/"processes.jsonl").open("x") as log:
        for run in plan:
            cfg = configs[run["variant"]]
            folder = args.out/run["run_id"]
            check_idle()
            print(run["run_id"], run["case_id"], run["variant"], flush=True)
            info = launch(args, cfg, run, folder)
            rows, header = audit_file(cfg, run, args, folder, identities)
            if expected:
                check = expected[run["case_id"]]
                require(all(r[k] == v for r in rows for k, v in check.items()), "prompt differs from tokenizer")
            results.extend(rows)
            print(json.dumps(dict(**run, **info, **header), allow_nan=False), file=log, flush=True)
    save(args.out/"revisions.json", identities)
    report = summarize(results, configs, args)
    with (args.out/"trials.jsonl").open("x") as stream:
        for row in results:
            print(json.dumps(row, allow_nan=False), file=stream)
    save(args.out/"summary.json", report)
    print(json.dumps(report["aggregate"]))
    require(not report["issues"], "; ".join(report["issues"]))
    return 2 if (not report["candidate_consistent"] or args.strict and not report["plain_exact"]) else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "model", "assistant", "out"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--baseline-binary", type=Path, help="add previous plain and chained controls")
    p.add_argument("--default-off", action="store_true", help="omit TREE_* overrides for plain and chain7")
    p.add_argument("--canonical-gqa", action="store_true",
                   help="use absolute-position GQA for current K=7 drafts, including chain7 (N=7 only)")
    p.add_argument("--eight-row", action="store_true",
                   help="enable and check eight-row INT4 startup for current K=7 drafts (N=7 only)")
    p.add_argument("--pair-eight-row", action="store_true",
                   help="with --eight-row, pair each current draft with the same route without EIGHT_ROW")
    p.add_argument("--check-prompts", action="store_true", help="verify prompt IDs using the W17 tokenizer helper")
    p.add_argument("--cxx", default="c++", help="compiler for --check-prompts or exact prefix cases")
    p.add_argument("--variants", nargs="+", choices=MODES, default=list(MODES)[:5])
    choices = p.add_mutually_exclusive_group()
    choices.add_argument("--cases", nargs="+", choices=CASES)
    choices.add_argument("--suite", choices=("smoke", "code-holdout", "long", "prefix"), default="smoke")
    p.add_argument("--trace", action="store_true",
                   help="replay trees, check paired eight-row dispatches and suppress timing comparisons")
    p.add_argument("--strict", action="store_true", help="also fail on any difference from plain")
    p.add_argument("--draft-depth", type=int, choices=(7,), default=7)
    p.add_argument("--max-seq-len", type=int)
    p.add_argument("--build-flags", help="record flags from the local build")
    p.add_argument("--timeout", type=float, help="per-process timeout in seconds")
    for key, value in (("chunk", 2048), ("tokens", 128), ("pairs", 10), ("repeat", 1), ("warmup", 1), ("seed", 1760)):
        p.add_argument("--"+key, type=int, default=value)
    args = p.parse_args(argv)
    if not args.cases:
        args.cases = list({"smoke": SMOKE, "code-holdout": HOLDOUT,
                           "long": ("8k", "32k", "128k"), "prefix": PREFIX_CASES}[args.suite])
    if args.max_seq_len is None:
        args.max_seq_len = 196608 if "128k" in args.cases else 65536
    if (len(set(args.cases)) != len(args.cases) or min(args.repeat, args.pairs, args.tokens, args.chunk) < 1
            or not args.tokens <= args.max_seq_len <= 1048576 or args.warmup < 0
            or args.timeout is not None and not 0 < args.timeout < math.inf):
        p.error("invalid run dimensions")
    try:
        with exclusive():
            return collect(args)
    except ERRORS as e:
        # Subprocess exceptions can contain full command lines. Preserve paths
        # and raw traces only in the designated private directory.
        p.error(str(e) if isinstance(e, ValueError) else f"{type(e).__name__} during collection")


if __name__ == "__main__":
    raise SystemExit(main())
