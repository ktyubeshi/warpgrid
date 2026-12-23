"""Probe 12 bilingual C++ edits including an identical resend and a branch rewind.

    python3 tools/mg_wave17_mixed.py --model M --dflash2 A --inplace-reuse exact --out exact.jsonl
    python3 tools/mg_wave17_mixed.py --model M --dflash2 A --inplace-reuse exact+tiled \\
        --short-tiles --append-tiles --partial-tiles --out tiled.jsonl
    python3 tools/mg_wave17_mixed.py --compare exact.jsonl tiled.jsonl --out pair.jsonl

The probe accepts the long-edit driver's --binary, --source-root, --draft-k, --timeout,
--max-chunk, --max-seq-len (8192), --tokens (512), and supported route flags.
The append experiments accept --direct32-append, --direct64-append and
--first-append {128,32}. A requested mode can have zero eligible calls.
Use --fixture-size 48 --plan to preview shorter inputs with the same edit tickets.
--plan uses canonical replies and only the tokenizer. Measurements carry actual visible
answers and check the final request again on an empty server. --branch-tiles also
checks the shortened request on its own empty server. Answers are never run.
Token-sequence, formatting and stop checks are distinct from reuse and digest parity.
Exit 1 indicates answer failures. Exit 2 indicates invalid evidence or a mismatch.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

if __package__:
    from . import mg_wave17 as wave, mg_wave17_edits as edits
else:
    import mg_wave17 as wave, mg_wave17_edits as edits

long, cache, server = edits.long, edits.cache, edits.server


class EvidenceError(ValueError):
    """Only fixed, non-sensitive error messages may be published."""


def check(condition, message):
    if not condition:
        raise EvidenceError(message)


FIXTURE_SIZE = 96


# Historical prices are the output of the original program, before the tickets.
# These cover the weight, order-value and destination boundaries that motivated the changes.
def fixture(size=FIXTURE_SIZE):
    records = ["case,grams,subtotal,zone,rush,points,old_fee,old_total"]
    weights = (1, 249, 250, 251, 499, 500, 501, 749, 750, 751, 999, 1000, 1001, 1999, 2000, 2001,
               4999, 5000, 5001, 9999, 10000, 10001, 19999, 20000)
    for j, weight in enumerate(weights):
        for zone, region in enumerate(("local", "mainland", "island", "remote")):
            amount = (900, 2499, 2500, 2501, 2999, 3000, 4500)[(j + 2*zone) % 7]
            rush = (j + zone) % 2
            points = (0, 50, 700)[(2*j + zone) % 3]
            fee = (0 if amount > 3000 else 290 + 40 * (weight // 250)) + 180*rush + 250*(zone == 3)
            total = amount + fee - min(amount, points)
            records.append(f"pkg{j:02d}{zone},{weight},{amount},{region},{rush},{points},{fee},{total}")
    return "\n".join(records[:size+1])


PROJECT_START = """I maintain a small C++17 checkout library. Please handle one review ticket at a time.
Each accepted reply replaces ONLY the named function body. Keep signatures and other
files unchanged. Use integer arithmetic on bounded, nonnegative inputs. Each answer
must contain ONLY the requested statements, one per line, semicolons included.
No Markdown, commentary, signatures or braces. Later tickets supersede earlier ones.

--- include/parcel.hpp
#pragma once
namespace shop {
enum class Zone { local, mainland, island, remote };
struct Basket {
    int subtotal;    // merchandise in yen, before points or delivery
    int grams;       // packed weight, at most 20 kg
    Zone zone;
    bool rush;
    int points;      // requested loyalty credit
};
bool waived(int subtotal);
int blocks(int grams);
int rush_fee(bool rush);
int zone_fee(Zone zone);
int credit(int points, int subtotal);
int handling(int subtotal);
int base_fee(int grams);
int delivery(const Basket& b);
int due(const Basket& b);
}

--- src/rates.cpp
#include "parcel.hpp"
namespace shop {
bool waived(int subtotal) { return subtotal > 3000; }
int blocks(int grams) { return grams / 250; }
int rush_fee(bool rush) { return rush ? 180 : 0; }
int zone_fee(Zone zone) { return zone == Zone::remote ? 250 : 0; }
int base_fee(int grams) { return 290 + 40 * blocks(grams); }
int delivery(const Basket& b) {
    const int base = waived(b.subtotal) ? 0 : base_fee(b.grams);
    return base + rush_fee(b.rush) + zone_fee(b.zone);
}
}

--- src/checkout.cpp
#include "parcel.hpp"
#include <algorithm>
namespace shop {
int credit(int points, int subtotal) { return std::min(points, subtotal); }
int handling(int subtotal) { return 0; }
int due(const Basket& b) {
    return b.subtotal + delivery(b) - credit(b.points, b.subtotal);
}
}

--- test/audit.cpp
#include "parcel.hpp"
#include <cassert>
#include <string_view>

namespace audit {
struct Record {
    std::string_view key;
    shop::Basket basket;
    int old_fee;
    int old_total;
};

struct Changes {
    int higher = 0;
    int lower = 0;
    int same = 0;
    int delivery_changed = 0;
    int largest_increase = 0;
    std::string_view largest_key;
};

Changes audit_prices(const Record* begin, const Record* end) {
    Changes report;
    for (auto it = begin; it != end; ++it) {
        const auto& b = it->basket;
        assert(b.grams >= 0 && b.grams <= 20000);
        const int pay = shop::due(b);
        const int fee = shop::delivery(b);
        assert(pay >= fee);
        const int delta = pay - it->old_total;
        if (fee != it->old_fee) ++report.delivery_changed;
        if (delta > 0) ++report.higher;
        if (delta < 0) ++report.lower;
        if (delta == 0) ++report.same;
        if (delta > report.largest_increase) {
            report.largest_increase = delta;
            report.largest_key = it->key;
        }
    }
    return report;
}
}

--- test/reference_before_migration.csv
The table documents the old prices. Update the library according to the tickets.
"""


def project(size):
    return PROJECT_START + fixture(size) + "\n--- end of project\n\n"


PROJECT = project(FIXTURE_SIZE)


@dataclass(frozen=True)
class Ticket:
    label: str
    task: str
    answer: str
    # Number of prior accepted exchanges to retain when starting an alternate branch.
    rewind_to: int | None = None

    def score(self, text):
        """Constrained token-sequence check. No normalization of literals or C++ execution."""
        # Token boundaries matter. For instance, 'returnx' is a single identifier.
        lex = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]*|[0-9]+|::|>=|<=|==|!=|\|\||&&|\+\+|--|[^ \t\n\r]")
        body = text.strip(" \t\n\r")
        correct = lex.findall(body) == lex.findall(self.answer)
        lines = len(body.splitlines()) == len(self.answer.splitlines())
        return dict(code_correct=correct, code_exact=body == self.answer, lines_correct=lines)


AREA = Ticket("islands",
    "Rates review. Mainland and local orders keep their zero surcharge. Island parcels "
    "now pay the SAME 250 yen as remote ones. For zone_fee use a single return "
    "statement with a ternary, checking zone against Zone::island first, then "
    "Zone::remote. Join the two explicit equality tests with ||, with no extra "
    "parentheses. Do not change delivery.",
    "return zone == Zone::island || zone == Zone::remote ? 250 : 0;")

# Reusing the identical ticket object means replay only, with no extra messages.
TICKETS = (
    Ticket("waiver",
        "Ticket 1, src/rates.cpp. A caller with exactly 2500 yen should now qualify "
        "for the base fee waiver. All larger baskets still qualify, but 2499 must not. "
        "Replace waived using subtotal on the left and an inclusive comparison. "
        "Reply with its single return statement only.",
        "return subtotal >= 2500;"),
    Ticket("weight",
        "次に blocks の端数切り捨てを直します。250 g ごとに切り上げ、0 g は 0、251 g は 2。"
        "grams に定数を足して括弧で囲み、250 で整数除算してください。return 文だけ。",
        "return (grams + 249) / 250;"),
    Ticket("express", "Set rush_fee to 220 yen for rush orders only. Keep the ternary. One return line.",
           "return rush ? 220 : 0;"),
    AREA, AREA,
    Ticket("pilot_credit",
        "法人向けの試験案です。credit で使えるポイントの上限を商品小計の 4 分の 1 に制限します。"
        "小数点以下は切り捨てて、std::min の第 1 引数は points のまま。return 文を 1 行だけ。",
        "return std::min(points, subtotal / 4);"),
    Ticket("pilot_handling",
        "The pilot adds a packing fee in handling for baskets strictly under 1200 yen. "
        "Charge 60 yen in that case, otherwise nothing. Use subtotal on the left "
        "of a strict comparison, true case first in a ternary. Reply with one return statement.",
        "return subtotal < 1200 ? 60 : 0;"),
    Ticket("pilot_total",
        "Wire both pilot changes into due. To keep points independent of shipping, "
        "compute the merchandise amount after points once, in a const int called net. "
        "Use b.subtotal minus credit with b.points and b.subtotal in signature order. "
        "Return net plus delivery(b) plus handling based on the original b.subtotal, "
        "in that order. Only the two statements on separate lines, no blank line.",
        "const int net = b.subtotal - credit(b.points, b.subtotal);\n"
        "return net + delivery(b) + handling(b.subtotal);"),
    Ticket("store_credit",
        "店頭向けの仕様変更です。credit の上限を商品小計の 5 分の 1 とします。"
        "std::min の最初の引数を points にして、整数除算で切り捨てます。return 文だけを返してください。",
        "return std::min(points, subtotal / 5);", rewind_to=4),
    Ticket("base", "In base_fee change the fixed 290 yen to 310, keeping everything else. Return line only.",
           "return 310 + 40 * blocks(grams);"),
    Ticket("store_handling",
        "送料無料の判定はそのまま使いましょう。handling では waived(subtotal) が真なら 0 円、"
        "そうでなければ 35 円を請求します。条件を反転せず、三項演算子の return 文 1 行のみ。",
        "return waived(subtotal) ? 0 : 35;"),
    Ticket("store_total",
        "Finish src/checkout.cpp by updating due. The receipt should group delivery "
        "and handling into one const int called fees. Add delivery(b) first, then "
        "handling using the original merchandise subtotal. On the next line return "
        "the original b.subtotal plus fees minus the credit for b.points and b.subtotal. "
        "Use the helpers in this order. Only the two replacement statements, one per line.",
        "const int fees = delivery(b) + handling(b.subtotal);\n"
        "return b.subtotal + fees - credit(b.points, b.subtotal);"),
)


def action(i):
    if i == 0:
        return "cold"
    if TICKETS[i] is TICKETS[i-1]:
        return "repeat"
    return "branch" if TICKETS[i].rewind_to is not None else "append"


def digest(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def trace(size):
    return digest([project(size), [(action(i), vars(t)) for i, t in enumerate(TICKETS)]])


TRACE = trace(FIXTURE_SIZE)
MATCH = ("response_match", "ids_match", "logits_match", "argmax_match")
SCORES = ("code_correct", "code_exact", "lines_correct", "answer_ok")
PROMPT = ("prompt_count", "prompt_sha256", "request_sha256")
OUTPUT = ("content_sha256", "reasoning_content_sha256", "generated", "finish")
IDENTITY = ("trace_sha256", "target_config_sha256", "draft_config_sha256", "tokenizer_sha256",
            "tokens", "context", "chunk", "k", "vocab")


def expected(kind, old, n, lcp, geo):
    if kind == "cold":
        check(old == lcp == 0 and n > 0, "cold_shape")
        return 0
    if kind == "repeat":
        check(lcp == old == n, "repeat_shape")
        return n
    if kind == "append":
        check(0 < old == lcp < n, "append_shape")
        return geo.append_hit(old, n)
    check(kind == "branch" and 0 < lcp < n < old, "rewind_shape")
    shortened = geo.branch_hit(old, n, lcp)
    if shortened is not None:
        return shortened
    base = lcp // geo.aligned_chunk * geo.aligned_chunk
    # The diverging chunk must have the same end and last/nonfinal role in both calls.
    if n <= base + geo.aligned_chunk:
        return base
    return long.expected_edit_hit(n, lcp, geo)


def request(history, text, tokens):
    return dict(model="Muse-Glimmer-1.5", messages=history + [cache.user(text)], temperature=0,
                max_tokens=tokens, stream=True, reasoning_effort="low")


def walk(args, encode, visit, geo):
    history, prior = [], None
    for i, ticket in enumerate(TICKETS):
        kind = action(i)
        if kind == "repeat":
            turn = prior
        else:
            if kind == "branch":
                history = history[:2*ticket.rewind_to]
            text = (project(args.fixture_size) if i == 0 else "") + ticket.task
            body = request(history, text, args.tokens)
            turn = cache.Turn(body, encode(body))
        old = prior.ids if prior else ()
        n, lcp = len(turn.ids), cache.common(old, turn.ids)
        check(n + args.tokens <= args.max_seq_len, "context")
        meta = dict(step=i+1, kind=kind, request_sha256=digest(turn.body),
                    expected_hit=expected(kind, len(old), n, lcp, geo), added=n-lcp, removed=len(old)-lcp)
        visible = visit(turn, ticket, meta)
        check(visible.strip(), "no_visible_history")
        # The identical resend is a replacement of the same exchange, never an extra pair.
        history = turn.body["messages"] + [dict(role="assistant", content=visible)]
        prior = turn
    return turn


def score(row, ticket, content):
    check(hashlib.sha256(content.encode()).hexdigest() == row["content_sha256"], "reply_digest")
    row.update(ticket.score(content))
    row["answer_ok"] = row["code_correct"] and row["lines_correct"] and row["finish"] == "stop"
    v, e = row["visible_ms"], row["elapsed_ms"]
    check(math.isfinite(e) and e > 0 and ((not content and v is None) or
          (v is not None and math.isfinite(v) and 0 < v <= e)), "stream_times")


def record(row):
    # Explicit allowlist. The first argmax ID and FP32 logits stay in memory.
    keys = ("req", "prompt_count", "prompt_sha256", "lcp", "cached", "recomputed", "prefill_rows",
            "short_tile_rows", "id_range_valid", "ids_sha256", "verification", "visible_ms",
            "elapsed_ms", "ttft_ms", "total_ms", *OUTPUT, *SCORES)
    keys += tuple(k for k in ("direct_append_panel", "first_append_alignment", "fine_edit_rows") if k in row)
    result = dict(logits_sha256=row["logits"]["sha256"], **{k: row[k] for k in keys})
    if "branch_tile_rows" in row:
        result["branch_tile_rows"] = row["branch_tile_rows"]
        result["branch_cache"] = {k: row["cache"][k] for k in ("committed", "hwm", "ds_start", "ds_end")}
    return result


def probe(args, encode, emit, vocab, geo):
    if args.plan:
        def preview(turn, ticket, meta):
            n = len(turn.ids)
            routes = expected_dispatch(n-meta["added"], n, meta["kind"] == "append", geo)
            emit(phase="input", prompt_count=n, prompt_sha256=turn.digest, **meta,
                 **{"expected_"+key: value for key, value in routes.items()})
            return ticket.answer

        walk(args, encode, preview, geo)
        return 0

    rows, values, repeat = [], None, None
    branch, extra = None, {}

    def visit(turn, ticket, meta):
        nonlocal values, repeat, branch
        row, current, text = send(turn, None)
        score(row, ticket, text)
        if meta["kind"] == "repeat":
            repeat = cache.compare_outputs(rows[-1], row, values, current)
        if geo.branch_tiles and meta["kind"] == "branch":
            branch = turn, ticket, row, current
        row.update(meta)
        rows.append(row)
        values = current
        emit(phase="edit", **meta, **record(row))
        return text

    with server.exclusive():
        server.check_idle()
        with long.measured(args, emit, vocab, geo, growing=True) as send:
            final = walk(args, encode, visit, geo)
        if geo.branch_tiles:
            turn, ticket, warm, previous = branch
            with long.measured(args, emit, vocab, geo, label="branch_server") as replay:
                ref, current, text = replay(turn, None)
                score(ref, ticket, text)
                emit(phase="branch_reference", request_sha256=digest(turn.body), **record(ref))
                extra["branch_fresh"] = cache.compare(warm, ref, previous, current)
        with long.measured(args, emit, vocab, geo, label="reference_server") as replay:
            cold, fresh_values, text = replay(final, None)
            score(cold, TICKETS[-1], text)
            emit(phase="reference", request_sha256=digest(final.body), **record(cold))
    fresh = cache.compare(rows[-1], cold, values, fresh_values)
    reuse = ((not geo.branch_tiles or any(r["branch_tile_rows"] for r in rows)) and
             all(r["cached"] == r["expected_hit"] for r in rows) and
             all(c[k] is True for c in (repeat, fresh, *extra.values()) for k in MATCH))
    answers = all(r["answer_ok"] for r in rows) and cold["answer_ok"]
    emit(phase="summary", counts={k: sum(r[k] for r in rows) for k in SCORES},
         repeat=repeat, fresh=fresh, answers_ok=answers, reuse_ok=reuse, **extra)
    return int(not answers) if reuse else 2


def run(args, emit):
    vocab, geo = long.layout(args)
    size = args.fixture_size
    emit(phase="plan", planned_only=args.plan, trace_sha256=trace(size), vocab=vocab, tokens=args.tokens,
         **({"fixture_size": size} if size != FIXTURE_SIZE else {}),
         context=args.max_seq_len, chunk=args.max_chunk, k=args.draft_k if args.dflash2 else None,
         target_config_sha256=server.sha(args.model / "config.json"),
         tokenizer_sha256=server.sha(args.model / "tokenizer.json"),
         draft_config_sha256=server.sha(args.dflash2 / "config.json") if args.dflash2 else None,
         **({"branch_tiles": True} if geo.branch_tiles else {}),
         **({"fine_edit": True} if geo.fine_edit else {}),
         **{k: getattr(args, k) for k in ("inplace_reuse", "layers_per_command", "short_tiles", "append_tiles",
                                        "partial_tiles", "resident_tiles", "resident_bf16", "prepack",
                                        "fine_append", "direct32_append", "direct64_append",
                                        "first_append") if hasattr(args, k)})
    with cache.tokenizer(args) as encode:
        return probe(args, encode, emit, vocab, geo)


def compare_outputs(a, b):
    paired = all(a[k] == b[k] for k in PROMPT)
    return dict(prompt_match=paired, response_match=all(a[k] == b[k] for k in OUTPUT) if paired else None,
                ids_match=a["ids_sha256"] == b["ids_sha256"] if paired else None,
                logits_match=a["logits_sha256"] == b["logits_sha256"] if paired else None)


def geometry(plan):
    # Earlier reports predate fine, direct and first. Accept whole absent feature
    # groups, but never interpret a partial group or non-boolean option as off.
    tiled = plan["inplace_reuse"] == "exact+tiled"
    direct = ("direct32_append", "direct64_append")
    flags = {k: plan[k] for k in ("short_tiles", "partial_tiles", "append_tiles")}
    flags.update({k: plan[k] for k in ("fine_append", "fine_edit", *direct) if k in plan})
    first = plan.get("first_append", 0)
    check(all(type(v) is bool for v in flags.values()) and
          type(first) is int and first in (0, 32, 128) and
          ("direct32_append" in plan) == ("direct64_append" in plan) and
          ("first_append" not in plan or "direct32_append" in plan) and
          (plan["chunk"] == 2048 if tiled else not any(flags.values())) and
          (not plan["partial_tiles"] or plan["short_tiles"]), "inconsistent reuse policy")
    if first or any(flags.get(k) for k in ("fine_append", *direct)):
        check(tiled and plan["partial_tiles"] and plan["append_tiles"] and plan["k"] in (None, 7)
              and plan.get("layers_per_command") == 0 and plan.get("resident_tiles") is False
              and plan.get("resident_bf16") == plan.get("prepack") == "off", "invalid append configuration")
    if flags.get("fine_edit"):
        check(tiled and plan["partial_tiles"] and plan["append_tiles"] and plan["k"] == 7 and
              plan.get("layers_per_command") == 0 and plan.get("resident_tiles") is False and
              plan.get("resident_bf16") == plan.get("prepack") == "off", "invalid fine edit configuration")
    if "first_append" in plan:
        flags["first_append"] = first
    branch = plan.get("branch_tiles", False)
    check(type(branch) is bool and (not branch or (
        plan["k"] == 7 and plan["context"] > 10240 and tiled and plan["append_tiles"] and plan["partial_tiles"]
        and plan["resident_bf16"] == plan["prepack"] == "off" and not plan["layers_per_command"]
        and not any(plan.get(k) for k in ("resident_tiles", "first_append", "fine_append", "fine_edit",
                                          "direct32_append", "direct64_append", "nvfp4_tiles")))),
          "incompatible branch settings")
    return cache.Geometry(2048, 2048+cache.SLACK, 2048 if plan["k"] else 0, 10240 if plan["k"] else 0,
                          aligned_chunk=plan["chunk"], exact=True, tiled=tiled, branch_tiles=branch, **flags)


def check_dispatch(row, old, append, geo):
    # Only the first residual call may start inside a tile. The live long
    # driver has already checked the ordered target and deferred DF2 events.
    n, pos = row["prompt_count"], row["cached"]
    parts = row["prefill_rows"]
    for rows in parts:
        check(rows == min(geo.aligned_chunk - pos % geo.aligned_chunk, n-pos), "prefill partition")
        pos += rows
    short = parts[0] if geo.short_tiles and parts and row["cached"] % 2048 and parts[0] < 385 else 0
    check(wave.integer(row["short_tile_rows"]) and row["short_tile_rows"] == short, "short dispatch")

    wanted = expected_dispatch(old, n, append, geo)
    for key in ("direct_append_panel", "first_append_alignment", "fine_edit_rows"):
        check((key in row) == (key in wanted) and
              (key not in wanted or (wave.integer(row[key]) and row[key] == wanted[key])), "append dispatch")


def expected_dispatch(old, n, append, geo):
    # The fixture has no same-length edits. This is a negative control.
    out = {"fine_edit_rows": 0} if geo.fine_edit else {}
    d32, d64 = getattr(geo, "direct32_append", False), getattr(geo, "direct64_append", False)
    if d32 or d64:
        direct = cache.direct_append_plan(old, n, d32, d64) if append else None
        out["direct_append_panel"] = direct[1] if direct else 0
    first = getattr(geo, "first_append", 0)
    if first:
        hit = cache.first_append_hit(old, n, first) if append else None
        out["first_append_alignment"] = first if hit is not None else 0
    return out


def read(path):
    data = list(wave.records([path]))
    phases = ["plan", "server"] + ["edit"]*len(TICKETS)
    if data and data[0].get("branch_tiles"):
        phases += ["branch_server", "branch_reference"]
    phases += ["reference_server", "reference", "summary"]
    check([r["phase"] for r in data] == phases, "incomplete trace")
    plan, summary = data[0], data[-1]
    rows = data[2:2+len(TICKETS)] + [data[-2]]

    def sha(value):
        return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)

    size = plan.get("fixture_size", FIXTURE_SIZE)
    check(wave.integer(size, 1) and size <= FIXTURE_SIZE and plan["trace_sha256"] == trace(size)
          and rows[0]["request_sha256"] == digest(request([], project(size) + TICKETS[0].task, plan["tokens"])),
          "wrong fixture")
    check(plan["planned_only"] is False and
          wave.integer(plan["tokens"], 1) and plan["tokens"] <= 2048 and
          wave.integer(plan["context"], plan["chunk"]) and plan["context"] <= 1 << 20 and
          wave.integer(plan["vocab"], 1) and
          (plan["k"] is None or (wave.integer(plan["k"], 1) and plan["k"] <= 15)) and
          plan["inplace_reuse"] in ("exact", "exact+tiled") and plan["chunk"] in (512, 1024, 2048) and
          sha(plan["target_config_sha256"]) and sha(plan["tokenizer_sha256"]) and
          (sha(plan["draft_config_sha256"]) if plan["k"] else plan["draft_config_sha256"] is None),
          "incorrect plan")
    check(sha(data[1]["binary_sha256"]) and data[1]["binary_sha256"] == data[-3]["binary_sha256"] and
          data[1]["configured_k"] == data[-3]["configured_k"] == (plan["k"] or 0), "different replay server")
    geo = geometry(plan)
    branch = geo.branch_tiles
    if branch:
        check(data[-5] == dict(data[1], phase="branch_server"), "different branch server")
        rows.append(data[-4])
    old = 0
    for i, r in enumerate(rows):
        cold = i >= len(TICKETS)
        n, lcp, hit = r["prompt_count"], r["lcp"], r["cached"]
        check(all(wave.integer(r[k]) for k in ("prompt_count", "lcp", "cached", "recomputed", "generated")) and
              0 <= hit <= lcp <= n and isinstance(r["prefill_rows"], list) and
              all(wave.integer(v, 1) for v in r["prefill_rows"]) and sum(r["prefill_rows"]) == n-hit,
              "invalid recomputation count")
        check(all(sha(r[k]) for k in ("request_sha256", "prompt_sha256", "content_sha256",
              "reasoning_content_sha256", "ids_sha256", "logits_sha256")) and r["id_range_valid"] is True
              and r["req"] == (1 if cold else i+1) and 0 < r["generated"] <= plan["tokens"]
              and r["content_sha256"] != hashlib.sha256(b"").hexdigest()
              and 0 < r["visible_ms"] <= r["elapsed_ms"] < math.inf
              and 0 < n <= plan["context"]-plan["tokens"] and r["recomputed"] == n-hit, "missing evidence")
        check(all(type(r[k]) is bool for k in SCORES) and r["finish"] in ("stop", "length") and
              r["answer_ok"] == (r["code_correct"] and r["lines_correct"] and r["finish"] == "stop"), "score")
        if not cold:
            check(r["step"] == i+1 and r["kind"] == action(i) and r["removed"] == old-lcp and
                  r["added"] == n-lcp and hit == r["expected_hit"] == expected(action(i), old, n, lcp, geo),
                  "unexpected reuse")
        else:
            check(lcp == hit == 0, "nonempty fresh reference")
        check_dispatch(r, old, not cold and action(i) == "append", geo)
        if branch:
            c = r["branch_cache"]
            is_branch = not cold and action(i) == "branch"
            check(wave.integer(r["branch_tile_rows"]) and r["branch_tile_rows"] == (n-hit if is_branch else 0),
                  "missing branch evidence")
            if not cold and i:
                minimum = old + rows[i-1]["generated"] - 1
                prior = rows[i-1]["branch_cache"]
                check(all(wave.integer(c[k]) for k in ("committed", "hwm", "ds_start", "ds_end")) and
                      minimum <= c["committed"] <= minimum+1 and c["committed"] <= c["hwm"] <= plan["context"]
                      and c["hwm"] >= prior["hwm"] and c["hwm"]-hit <= cache.SLACK and
                      hit <= c["ds_end"] <= c["committed"] and
                      max(0, prior["ds_start"], c["ds_end"]-geo.df2_ring) <= c["ds_start"] <= max(0,hit-2048),
                      "invalid branch history")
            else:
                check(c == dict(committed=0,hwm=0,ds_start=-1,ds_end=0), "dirty reference")
            if is_branch:
                check(hit == geo.branch_hit(old, n, lcp) and c["ds_end"] >= old and
                      r["prefill_rows"] == [n-hit] and r["short_tile_rows"] == n-hit, "invalid branch evidence")
        else:
            check("branch_cache" not in r and "branch_tile_rows" not in r, "unexpected branch evidence")
        if i > len(TICKETS):
            warm = next(row for row in rows[:len(TICKETS)] if row["kind"] == "branch")
            same = summary["branch_fresh"]
            check(all(same[k] is True for k in MATCH) and all(compare_outputs(warm, r).values()) and
                  same["max_abs"] == same["relative_l2"] == 0 and
                  r["prefill_rows"] == [min(2048, n-pos) for pos in range(0, n, 2048)] and
                  all(warm[k] == r[k] for k in SCORES), "branch cold mismatch")
        elif cold or action(i) == "repeat":
            same = summary["fresh" if cold else "repeat"]
            check(all(same[k] is True for k in MATCH) and all(compare_outputs(rows[i-1], r).values()),
                  "replay mismatch")
        old = n
    check(summary["reuse_ok"] is True and summary["answers_ok"] is all(r["answer_ok"] for r in rows)
          and summary["counts"] == {k: sum(r[k] for r in rows[:len(TICKETS)]) for k in SCORES}, "invalid summary")
    return plan, rows[:len(TICKETS)+1], summary["answers_ok"]


def compare(paths, emit):
    a, left, x = read(paths[0])
    b, right, y = read(paths[1])
    check(all(a[k] == b[k] for k in IDENTITY), "different model, tokenizer or request settings")
    emit(phase="pair", left_sha256=server.sha(paths[0]), right_sha256=server.sha(paths[1]))
    failed = []
    for i, (u, v) in enumerate(zip(left, right)):
        same = compare_outputs(u, v)
        if same["response_match"]:
            check(all(u[k] == v[k] for k in SCORES), "different scores on identical answers")
        if not all(same.values()):
            failed.append(i+1)
        emit(phase="check", step=i+1, kind=action(i) if i < len(TICKETS) else "fresh", **same)
    emit(phase="summary", mismatches=failed, reuse_ok=not failed, answers_ok=x and y)
    return 2 if failed else int(not (x and y))


def options(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--compare", type=Path, nargs=2, metavar=("LEFT", "RIGHT"))
    p.add_argument("--fixture-size", type=int, metavar="N",
                   help="keep the first N historical CSV rows (1..96, default 96)")
    p.add_argument("--branch-tiles", action="store_true",
                   help="verify short INT4 branch reuse with K7, full rings and --resident-control")
    p.add_argument("--out", type=Path, required=True)
    args, rest = p.parse_known_args(argv)
    if args.compare:
        if rest or args.branch_tiles or args.fixture_size is not None:
            p.error("offline comparison accepts only --compare and --out")
        return args
    if any(v.split("=")[0] in ("--steps", "--lines", "--seed", "--grow-to") for v in rest):
        p.error("the project and edit sequence are fixed")
    size = FIXTURE_SIZE if args.fixture_size is None else args.fixture_size
    if not 1 <= size <= FIXTURE_SIZE:
        p.error("use 1..96 historical rows")
    run = long.options(["--tokens", "512", "--max-seq-len", "8192", "--out", str(args.out), *rest], edits=True)
    run.fixture_size = size
    run.branch_tiles = args.branch_tiles
    if run.branch_tiles and (not run.dflash2 or run.draft_k != 7 or run.max_seq_len <= 10240 or
                             not run.partial_tiles or not run.append_tiles or not run.resident_control or
                             run.fine_edit or run.fine_append or run.first_append or
                             run.direct32_append or run.direct64_append):
        p.error("--branch-tiles needs K7, --max-seq-len >10240, --short-tiles --append-tiles "
                "--partial-tiles --resident-control and no fine, direct or first modes")
    return run


def main(argv=None):
    args = options(argv)
    with args.out.open("x", encoding="utf8") as out:
        def emit(**row):
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            keys = ("step", "kind", "prompt_count", "cached", "answer_ok", "reuse_ok", "answers_ok", "reason")
            print(row["phase"], *(f"{k}={row[k]}" for k in keys if k in row), flush=True)
        try:
            return compare(args.compare, emit) if getattr(args, "compare", None) else run(args, emit)
        except Exception as exc:
            # Parser and server exceptions can include response text.
            emit(phase="failure", reason=str(exc) if isinstance(exc, EvidenceError) else type(exc).__name__)
            return 2


if __name__ == "__main__":
    raise SystemExit(main())
