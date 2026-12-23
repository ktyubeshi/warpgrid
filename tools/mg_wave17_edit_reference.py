"""Validate a complete measured edits archive before comparing one live process.

The reference includes a separate cold process. Check each prompt before sending
it and every result before continuing. Only timings and recomputed reuse geometry
may change. A supplied hash checks file integrity. The archive cannot attest weights.
"""
from collections import deque
from dataclasses import replace
import hashlib
import json
import math
import re

if __package__:
    from . import mg_wave17 as wave, mg_wave17_cache as cache, mg_wave17_long as long
    from . import mg_wave17_server as server, mg_wave17_session as session
else:
    import mg_wave17 as wave, mg_wave17_cache as cache, mg_wave17_long as long
    import mg_wave17_server as server, mg_wave17_session as session


ROUTE_FIELDS = {"cached", "cache", "source", "reason", "recomputed", "shared_recomputed", "expected_hit",
                "selected_rewind", "physical_rewind", "retained_from", "prefill_rows",
                "tile_rows_reused", "short_tile_rows", "fine_edit_rows", "first_append_alignment", "direct_append_panel"}


def _same(a, b):
    # Live width histograms are Counters. Compare their JSON representation,
    # preserving the distinction between a boolean and an integer.
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


class ArchivedReference:
    """Check a complete measured trajectory and its independently cold final edit."""

    def __init__(self, args, plan, vocab, geo):
        raw = args.reference.read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        pin = args.reference_sha256
        wave.require(pin is None or pin == self.digest, "wrong reference SHA-256")
        data = [json.loads(line, object_pairs_hook=wave.unique_fields,
                           parse_constant=lambda _: wave.require(False, "nonfinite reference"))
                for line in raw.splitlines()]
        wave.require(raw.endswith(b"\n") and len(data) >= 6 and all(type(r) is dict for r in data),
                     "incomplete edits reference")
        config, start, *rows, fresh, cold, summary = data
        binary = server.sha(args.binary)
        self.source = start["binary_sha256"]
        wave.require(re.fullmatch("[a-f0-9]{64}", self.source) and (self.source == binary or pin),
                     "different probe binary requires --reference-sha256")
        expected = dict(phase="server", configured_k=plan["k"] or 0, binary_sha256=self.source, kv_mib=start["kv_mib"])
        wave.require(wave.integer(start["kv_mib"], 1) and _same(start, expected) and
                     _same(fresh, dict(start, phase="reference_server")), "different reference servers")

        # W41 predates the optional fine, direct and first-append controls and
        # explicit off settings. Only those reuse choices may change.
        def profile(p):
            p = dict(p)
            fields = ("resident_tiles", "resident_bf16", "prepack", "fine_append",
                      "direct32_append", "direct64_append", "first_append", "fine_edit")
            present = tuple(k for k in fields if k in p)
            wave.require(present == fields[:len(present)] and len(present) in (0, 3, 4, 6, 7, 8),
                         "incomplete reference switches")
            flags = {k: p.pop(k, False) for k in ("fine_edit", "fine_append", "direct32_append", "direct64_append")}
            wave.require(all(type(v) is bool for v in flags.values()), "invalid reference switches")
            first = flags["first_append"] = p.pop("first_append", 0)
            weights = p.pop("resident_bf16", None), p.pop("prepack", None)
            wave.require(wave.integer(first) and first in (0, 32, 128) and p.pop("resident_tiles", False) is False
                         and weights in ((None, None), ("off", "off")), "unsupported reference settings")
            if any(flags.values()):
                wave.require(weights == ("off", "off") and p["append_tiles"] and p["partial_tiles"]
                             and p["short_tiles"] and p["k"] in (None, 7) and (p["k"] or not flags["fine_edit"]),
                             "inconsistent reference switches")
            return p, flags

        original, flags = profile(config)
        wave.require(_same(original, profile(plan)[0]), "different reference workload or model")
        source = replace(geo, **flags)
        steps = []
        length = 0
        for i, delta in enumerate(session.DELTAS * (args.length // sum(session.DELTAS)), 1):
            length += delta
            wave.require(rows[len(steps)]["prompt_count"] == length, "invalid history growth")
            steps.append(("history_first" if i == 1 else "history_append", i))
            if i % 8 == 7:
                steps.append(("history_rewind", i))
            if i % 8 == 0:
                steps.extend([("history_edit", i), ("history_repeat", i)])
        if steps:
            n = len(steps)
            g = rows[n]
            first, middle, last = g["positions"]
            wave.require(0 < first < 512 and abs(middle-length//2) <= 512 and length-256 < last < length
                         and _same(g, dict(phase="history_geometry", positions=g["positions"],
                                           requests=n, correct=n, stopped=n)), "incomplete history")
            steps.append(("history_geometry", None))
        steps.extend(("edit", i) for i in range(1, args.steps+1))
        wave.require([(r["phase"], r.get("step")) for r in rows] == steps and cold["phase"] == "reference",
                     "missing independent replay or incomplete trajectory")
        self.events = deque([dict(start, binary_sha256=binary), *rows])
        self.geo, self.high = geo, (0, 0)
        self.cold = cold
        self.count = previous = 0
        for index, r in enumerate(rows):
            if r["phase"] == "history_geometry":
                continue
            self.count += 1
            self.validate(r, self.count, previous, source, plan, vocab)
            if r["phase"] == "history_repeat":
                replay = cache.compare_outputs(r, rows[index-1])
                wave.require(all(replay.values()) and _same(replay, r["replay"]), "invalid history replay")
            previous = r["prompt_count"]
        self.validate(cold, 1, 0, source, plan, vocab)
        last = rows[-1]
        wave.require(cold.keys() == last.keys() - {"growth", "step", "shared_recomputed", "expected_hit"} and
                     all(cache.compare(last, cold).values()) and _same(cold["logits"], dict(last["logits"], req=1))
                     and _same(cold["verification"], last["verification"]) and cold["code_exact"] is last["code_exact"],
                     "archived final edit differs from independent replay")
        n = args.steps
        expected = dict(phase="summary", checked=n, stopped=n, correct=n, one_line=n,
                        exact=sum(r["code_exact"] for r in rows[-n:]), reference_valid=True,
                        response_match=True, ids_match=True, logits_match=True, argmax_match=True,
                        max_abs=0.0, relative_l2=0.0, max_child_rss_bytes=summary["max_child_rss_bytes"])
        rss = summary["max_child_rss_bytes"]
        wave.require((rss is None or wave.integer(rss)) and _same(summary, expected), "invalid reference summary")

    @staticmethod
    def validate(r, req, previous, geo, plan, vocab):
        n, h, g, lcp = (r[k] for k in ("prompt_count", "cached", "generated", "lcp"))
        check = wave.require
        check(wave.integer(n, 1) and n+plan["tokens"] <= plan["context"] and wave.integer(g, 1)
              and g <= plan["tokens"] and r["finish"] == "stop" and r["id_range_valid"] is True
              and _same([r["req"], r["slot"], r["prefill_cut"]], [req, 0, 0]) and wave.integer(lcp)
              and all(type(r[k]) in (float, int) for k in ("ttft_ms", "total_ms", "visible_ms", "elapsed_ms"))
              and 0 < r["ttft_ms"] <= r["total_ms"] < math.inf
              and 0 < r["visible_ms"] <= r["elapsed_ms"] < math.inf, "invalid reference request")
        z, v = r["logits"], r["verification"]
        digests = [r[k+"_sha256"] for k in ("prompt", "content", "reasoning_content", "ids")] + [z["sha256"]]
        check(all(re.fullmatch("[a-f0-9]{64}", d) for d in digests) and z["req"] == req and z["count"] == vocab
              and z["finite"] == 1 and wave.integer(z["argmax"]) and z["argmax"] < vocab
              and math.isfinite(z["top1_top2_gap"]) and z["top1_top2_gap"] >= 0, "invalid reference hashes or logits")
        k = plan["k"]
        wave.check_width(dict(v, policy="fixed" if k else "plain", requested_k=k, configured_k=k or 0))
        check((v["prompt_tokens"], v["completion_tokens"], v["finish_reason"], v["steps"]) ==
              (n, g, "stop", r["spec_steps"]) and
              (not k or g == 1 or plan["tokens"] < k+2 or str(k) in v["widths"]),
              "inconsistent reference verification")
        if r["phase"].startswith("history_"):
            check(r["exact_format"] is True and r["ordered"] is True and
                  _same(r["matched"], [True] * (3 if n == plan["grow_to"] else 1)), "invalid reference history")
        else:
            check(r["code_correct"] is True and r["one_line"] is True and type(r["code_exact"]) is bool,
                  "incorrect reference answer")
        c = r["cache"]
        if not previous:
            check(_same(c, dict(req=1, slot=0, committed=0, hwm=0, lcp=0, hit=0, ds_start=-1,
                               ds_end=0, source="none", reason="cold")) and lcp == 0 and
                  _same([r["candidate"], r["prompt_length_delta"], r["retained_from"]], [0, n, 0]) and
                  all(r[k] is None for k in ("prompt_rewind", "physical_rewind", "committed_rewind")),
                  "nonempty reference server")
        check(wave.integer(h) and h <= lcp <= min(n, previous) and c["req"] == req and c["slot"] == 0
              and (lcp == previous if n > previous else n == previous)
              and wave.integer(c["hwm"]) and wave.integer(c["committed"])
              and r["prompt_length_delta"] == n-previous and c["hwm"] >= c["committed"] >= h
              and _same(r, ArchivedReference.project(r, previous, geo)), "invalid reference cache or prefill")

    @staticmethod
    def project(r, previous, geo):
        # Recompute only the reuse-dependent fields. In particular a first
        # append can turn a partition miss into a hit (or vice versa).
        n, lcp = r["prompt_count"], r["lcp"]
        if not previous:
            h = 0
        elif n == previous:
            h = n if r["phase"] == "history_repeat" else long.expected_edit_hit(n, lcp, geo)
        else:
            h = geo.append_hit(previous, n)
        source = "inplace" if h else "none"
        reason = "ok" if h else "partition" if previous else "cold"
        c = dict(r["cache"], source=source, reason=reason, hit=h)
        parts, pos = [], h
        while pos < n:
            parts.append(min(n-pos, geo.aligned_chunk - pos % geo.aligned_chunk))
            pos += parts[-1]
        short = parts[0] if geo.short_tiles and parts and h % 2048 and parts[0] < 385 else 0
        route = dict(cache=c, cached=h, source=source, reason=reason, recomputed=n-h, prefill_rows=parts,
                     short_tile_rows=short, selected_rewind=c["hwm"]-h if h else None,
                     physical_rewind=c["hwm"]-lcp if previous else None, retained_from=max(0, c["hwm"]-geo.ring))
        if geo.tiled:
            route["tile_rows_reused"] = 0 if h == n else h % 2048
        if r["phase"] != "reference":
            route["shared_recomputed"] = lcp-h
        if r["phase"] not in ("reference", "history_first", "history_repeat"):
            route["expected_hit"] = h
        if geo.fine_edit:
            route["fine_edit_rows"] = short if geo.edit_hit(previous, n, lcp) == h else 0
        if geo.first_append:
            first = cache.first_append_hit(previous, n, geo.first_append)
            route["first_append_alignment"] = geo.first_append if first == h else 0
        if geo.direct32_append or geo.direct64_append:
            direct = cache.direct_append_plan(previous, n, geo.direct32_append, geo.direct64_append)
            route["direct_append_panel"] = direct[1] if direct and direct[0] == h else 0
        return dict(route, **{k: v for k, v in r.items() if k not in ROUTE_FIELDS})

    def before(self, turn):
        r = self.events[0]
        wave.require(r["prompt_count"] == len(turn.ids) and r["prompt_sha256"] == turn.digest,
                     "different archived input before dispatch")

    @staticmethod
    def check_high_water(previous, archived, live):
        x, y = previous
        wave.require(archived >= x and live >= y and max(archived, y) == max(live, x),
                     "incompatible cache high water")

    def check(self, row):
        saved = self.events.popleft()
        if "cache" in saved:
            # A previous miss reset the high water. A previous hit retained
            # it. Both observed maxima must admit the same physical writes.
            a, b = saved["cache"]["hwm"], row["cache"]["hwm"]
            self.check_high_water(self.high, a, b)
            self.high = (a if saved["cached"] else 0, b if row["cached"] else 0)
            previous = saved["prompt_count"] - saved["prompt_length_delta"]
            saved = self.project(dict(saved, cache=dict(saved["cache"], hwm=b)), previous, self.geo)
            for k in ("ttft_ms", "visible_ms", "elapsed_ms", "total_ms"):
                saved[k] = row[k]
        wave.require(_same(saved, row), "archived edit trajectory differs at " + row["phase"])
