#!/usr/bin/env python3
"""Causal offline speculative-lookup & Dynamic Engram replay tool (Wave 4 E22).

Replays E23-B (ngram_full), E23-C (prompt_only), and E24 (Dynamic Engram) causally
over Wave 3 greedy token streams written by WARPGRID_MG_LOOKUP_TRACE=replay.
Cross-checks every recorded round against C++ shadow proposals in rounds.jsonl.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

MASK64 = (1 << 64) - 1
K_MAX_CANDIDATE = 16
K_MAX_OCCS = 10
K_MAX_CONTS = 3


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def hash_key(tokens: Sequence[int]) -> int:
    h = splitmix64(0x517CC1B727220A95 ^ (len(tokens) & MASK64))
    for tok in tokens:
        u = tok & 0xFFFFFFFF
        h = splitmix64(h ^ ((u + 0x9E3779B97F4A7C15) & MASK64))
    return h


def classify_origin(key_start: int, cont_end_exclusive: int, prompt_len: int) -> str:
    if key_start < 0 or cont_end_exclusive <= key_start:
        return "none"
    if cont_end_exclusive <= prompt_len:
        return "prompt"
    if key_start >= prompt_len:
        return "generated"
    return "boundary"


def lcp_len(a: Sequence[int], b: Sequence[int]) -> int:
    m = min(len(a), len(b))
    i = 0
    while i < m and a[i] == b[i]:
        i += 1
    return i


@dataclass
class Proposal:
    hit: bool = False
    source: str = "none"
    matched_n: int = 0
    key_start: int = -1
    cont_pos: int = -1
    avail: int = 0
    len: int = 0
    support: int = 0
    last_seen_pos: int = -1
    origin: str = "none"
    cooldown_active: bool = False
    tokens: List[int] = field(default_factory=list)


def ngram_lookup_full(
    hist: Sequence[int],
    anchor_tok: int,
    max_k: int,
    min_order: int = 2,
    max_order: int = 4,
    min_cont: int = 1,
    prompt_len: int = 0,
) -> Proposal:
    if max_k <= 0 or min_cont <= 0 or max_order < min_order:
        return Proposal()
    eff_k = min(max_k, K_MAX_CANDIDATE)
    hlen = len(hist)
    if hlen < 3:
        return Proposal()
    for n in range(max_order, min_order - 1, -1):
        if hlen < n:
            continue
        for start in range(hlen - n, -1, -1):
            if start + n >= hlen:
                continue
            if hist[start + n - 1] != anchor_tok:
                continue
            ok = True
            for m in range(n - 1):
                if hist[start + m] != hist[hlen - (n - 1) + m]:
                    ok = False
                    break
            if not ok:
                continue
            raw_avail = hlen - (start + n)
            avail = min(eff_k, raw_avail)
            if avail < min_cont:
                continue
            return Proposal(
                hit=True,
                source="ngram_full",
                matched_n=n,
                key_start=start,
                cont_pos=start + n,
                avail=raw_avail,
                len=avail,
                support=1,
                last_seen_pos=start + n,
                origin=classify_origin(start, start + n + avail, prompt_len),
                cooldown_active=False,
                tokens=list(hist[start + n : start + n + avail]),
            )
    return Proposal()


def ngram_lookup_prompt_only(
    hist: Sequence[int],
    prompt_len: int,
    anchor_tok: int,
    max_k: int,
    min_order: int = 2,
    max_order: int = 4,
    min_cont: int = 1,
) -> Proposal:
    if max_k <= 0 or min_cont <= 0 or max_order < min_order or prompt_len <= 0:
        return Proposal()
    eff_k = min(max_k, K_MAX_CANDIDATE)
    hlen = len(hist)
    search_end = min(prompt_len, hlen)
    if search_end < min_order + min_cont:
        return Proposal()
    for n in range(max_order, min_order - 1, -1):
        if hlen < n - 1 or search_end < n + min_cont:
            continue
        for start in range(search_end - n - min_cont, -1, -1):
            if hist[start + n - 1] != anchor_tok:
                continue
            ok = True
            for m in range(n - 1):
                if hist[start + m] != hist[hlen - (n - 1) + m]:
                    ok = False
                    break
            if not ok:
                continue
            raw_avail = search_end - (start + n)
            avail = min(eff_k, raw_avail)
            if avail < min_cont:
                continue
            return Proposal(
                hit=True,
                source="prompt_only",
                matched_n=n,
                key_start=start,
                cont_pos=start + n,
                avail=raw_avail,
                len=avail,
                support=1,
                last_seen_pos=start + n,
                origin="prompt",
                cooldown_active=False,
                tokens=list(hist[start + n : start + n + avail]),
            )
    return Proposal()


class _EngramEntry:
    __slots__ = (
        "key",
        "key_end_pos",
        "last_seen_pos",
        "cooldown_until_pos",
        "occ_pos",
        "consecutive_full_rejects",
        "trials",
        "total_accepted",
        "full_rejects",
    )

    def __init__(self, key: Tuple[int, ...], cont_pos: int):
        self.key = key
        self.key_end_pos = cont_pos
        self.last_seen_pos = cont_pos
        self.cooldown_until_pos = 0
        self.occ_pos: List[int] = [cont_pos]
        self.consecutive_full_rejects = 0
        self.trials = 0
        self.total_accepted = 0
        self.full_rejects = 0


class DynamicEngramIndex:
    """Causal Python mirror of ink::MgDynamicEngramIndex."""

    def __init__(
        self,
        orders: Sequence[int] = (4, 8, 16, 32),
        max_k: int = 7,
        ring_capacity: int = 65536,
        max_occs_per_key: int = K_MAX_OCCS,
        max_conts: int = K_MAX_CONTS,
        cooldown_strikes: int = 2,
        cooldown_tokens: int = 16,
    ):
        self.orders_desc = sorted({int(o) for o in orders if int(o) >= 1}, reverse=True)
        self.max_k = min(max(1, int(max_k)), K_MAX_CANDIDATE)
        self.ring_cap = max(4, int(ring_capacity))
        self.max_occs = min(max(1, int(max_occs_per_key)), K_MAX_OCCS)
        self.max_conts = min(max(1, int(max_conts)), K_MAX_CONTS)
        self.cooldown_strikes = max(1, int(cooldown_strikes))
        self.cooldown_tokens = max(0, int(cooldown_tokens))
        self.reset()

    def reset(self) -> None:
        self.ring: List[int] = [0] * self.ring_cap
        self.end_pos = 0
        self.prompt_len = 0
        self.entries: Dict[Tuple[int, ...], _EngramEntry] = {}

    def build_from_prompt(self, toks: Sequence[int]) -> None:
        self.reset()
        self.prompt_len = len(toks)
        for t in toks:
            self.append_token(int(t))

    def _min_valid(self) -> int:
        return max(0, self.end_pos - self.ring_cap)

    def append_token(self, tok: int) -> None:
        p = self.end_pos
        min_after_write = max(0, (p + 1) - self.ring_cap)
        for n in self.orders_desc:
            if p < n:
                continue
            ks = p - n
            if ks < min_after_write:
                continue
            key = tuple(self.ring[(ks + i) % self.ring_cap] for i in range(n))
            e = self.entries.get(key)
            if e is None:
                self.entries[key] = _EngramEntry(key, p)
            else:
                if p not in e.occ_pos:
                    if len(e.occ_pos) < self.max_occs:
                        e.occ_pos.append(p)
                    else:
                        # Mirror circular overwrite of oldest occ slot
                        e.occ_pos.pop(0)
                        e.occ_pos.append(p)
                    e.key_end_pos = p
                    e.last_seen_pos = p
        self.ring[p % self.ring_cap] = tok
        self.end_pos = p + 1

    def lookup_top3(
        self,
        anchor_tok: int,
        max_k: int,
        max_out: int = K_MAX_CONTS,
        skip_cooldown: bool = False,
    ) -> List[Proposal]:
        eff_k = min(max_k, self.max_k, K_MAX_CANDIDATE)
        eff_out = min(max_out, self.max_conts)
        if eff_k <= 0 or eff_out <= 0:
            return []
        min_valid = self._min_valid()
        for n in self.orders_desc:
            if self.end_pos < n - 1:
                continue
            ps = self.end_pos - (n - 1)
            if ps < min_valid:
                continue
            qkey = tuple(
                self.ring[(ps + i) % self.ring_cap] for i in range(n - 1)
            ) + (anchor_tok,)
            e = self.entries.get(qkey)
            if e is None:
                continue
            if e.key_end_pos < n or e.key_end_pos - n < min_valid:
                continue
            cooled = self.end_pos < e.cooldown_until_pos
            if skip_cooldown and cooled:
                continue
            # Group exact (len, tokens) — never merge truncated tail with longer continuation.
            groups: Dict[Tuple[int, ...], List[int]] = {}
            for op in e.occ_pos:
                if op < 0 or op >= self.end_pos or op - n < min_valid:
                    continue
                raw_avail = self.end_pos - op
                if raw_avail <= 0:
                    continue
                clen = min(eff_k, raw_avail)
                ctoks = tuple(self.ring[(op + j) % self.ring_cap] for j in range(clen))
                g = groups.get(ctoks)
                if g is None:
                    groups[ctoks] = [1, op, raw_avail]  # [support, last_seen_pos, raw_avail]
                else:
                    g[0] += 1
                    if op > g[1]:
                        g[1] = op
                        g[2] = raw_avail
            if not groups:
                continue
            ranked = sorted(
                groups.items(),
                key=lambda kv: (-kv[1][0], -kv[1][1], -kv[1][1]),
            )
            out: List[Proposal] = []
            for ctoks, meta in ranked[:eff_out]:
                support, op, raw_avail = meta
                out.append(
                    Proposal(
                        hit=True,
                        source="dynamic_engram",
                        matched_n=n,
                        key_start=op - n,
                        cont_pos=op,
                        avail=raw_avail,
                        len=len(ctoks),
                        support=support,
                        last_seen_pos=op,
                        origin=classify_origin(op - n, op + len(ctoks), self.prompt_len),
                        cooldown_active=cooled,
                        tokens=list(ctoks),
                    )
                )
            return out
        return []

    def record_outcome(self, prop: Proposal, accepted_len: int, post_commit_end_pos: int) -> None:
        if not prop.hit or prop.matched_n <= 0:
            return
        n = prop.matched_n
        min_valid = self._min_valid()
        if prop.key_start < min_valid or prop.key_start + n > self.end_pos:
            return
        key = tuple(self.ring[(prop.key_start + i) % self.ring_cap] for i in range(n))
        e = self.entries.get(key)
        if e is None:
            return
        acc = max(0, int(accepted_len))
        e.trials += 1
        e.total_accepted += acc
        if acc == 0:
            e.full_rejects += 1
            e.consecutive_full_rejects += 1
            if e.consecutive_full_rejects >= self.cooldown_strikes:
                e.cooldown_until_pos = post_commit_end_pos + self.cooldown_tokens
                e.consecutive_full_rejects = 0
        else:
            e.consecutive_full_rejects = 0


def _props_match(cpp_p: dict, py_p: Proposal) -> bool:
    if bool(cpp_p.get("hit", False)) != py_p.hit:
        return False
    if not py_p.hit:
        return True
    return (
        cpp_p.get("matched_n") == py_p.matched_n
        and cpp_p.get("key_start") == py_p.key_start
        and cpp_p.get("cont_pos") == py_p.cont_pos
        and cpp_p.get("len") == py_p.len
        and cpp_p.get("support") == py_p.support
        and cpp_p.get("origin") == py_p.origin
        and cpp_p.get("tokens") == py_p.tokens
    )


class StrategyStats:
    def __init__(self, name: str, is_oracle: bool = False, max_k: int = 7):
        self.name = name
        self.is_oracle = is_oracle
        self.max_k = max_k
        self.rounds = 0
        self.hits = 0
        self.cooldown_skipped = 0
        self.cand_len_sum = 0
        self.lcp_sum = 0
        self.full_rejects = 0
        self.wins = 0
        self.ties = 0
        self.losses = 0
        self.df2_acc_sum = 0
        self.df2_ms_sum = 0.0
        self.lookup_ms_sum = 0.0
        self.est_uncond_ms_sum = 0.0
        self.est_uncond_comm_sum = 0
        self.est_df2_comm_sum = 0
        self.cond_elig = [0] * max_k
        self.cond_match = [0] * max_k
        self.origin_hits: Dict[str, int] = collections.Counter()
        self.origin_lcp_sum: Dict[str, int] = collections.Counter()
        self.origin_wins: Dict[str, int] = collections.Counter()
        self.origin_losses: Dict[str, int] = collections.Counter()
        # Per-round tuples for expected-rate routing simulation: (df2_ms, df2_comm, hit_verify_ms, hit_comm, lookup_ms, cand_len, matched_n, origin, hit)
        self.hit_records: List[Tuple[float, int, float, int, float, int, int, str, bool]] = []

    def add_round(
        self,
        prop: Optional[Proposal],
        gt_after_anchor: Sequence[int],
        df2_acc: int,
        df2_ms: float,
        lookup_ms: float,
        verify_ms_for_len: Optional[float],
        was_cooldown_skipped: bool = False,
    ) -> int:
        self.rounds += 1
        self.df2_acc_sum += df2_acc
        self.df2_ms_sum += df2_ms
        self.lookup_ms_sum += lookup_ms
        self.est_df2_comm_sum += df2_acc + 1
        if was_cooldown_skipped:
            self.cooldown_skipped += 1
        if prop is None or not prop.hit or prop.len <= 0:
            self.est_uncond_ms_sum += df2_ms + lookup_ms
            self.est_uncond_comm_sum += df2_acc + 1
            self.hit_records.append((df2_ms, df2_acc + 1, df2_ms, df2_acc + 1, lookup_ms, 0, 0, "none", False))
            return -1

        self.hits += 1
        self.cand_len_sum += prop.len
        match_n = lcp_len(prop.tokens, gt_after_anchor)
        self.lcp_sum += match_n
        if match_n == 0:
            self.full_rejects += 1
        if match_n > df2_acc:
            self.wins += 1
            self.origin_wins[prop.origin] += 1
        elif match_n == df2_acc:
            self.ties += 1
        else:
            self.losses += 1
            self.origin_losses[prop.origin] += 1
        self.origin_hits[prop.origin] += 1
        self.origin_lcp_sum[prop.origin] += match_n

        # Right-censored conditional acceptance:
        # Position j is eligible only if prefix < j matched AND both candidate and ground truth have token j.
        for j in range(min(prop.len, self.max_k)):
            if j > match_n:
                break
            if j >= len(gt_after_anchor):
                # Right-censored by EOS/budget boundary.
                break
            self.cond_elig[j] += 1
            if prop.tokens[j] == gt_after_anchor[j]:
                self.cond_match[j] += 1

        if verify_ms_for_len is not None:
            self.est_uncond_ms_sum += verify_ms_for_len + lookup_ms
            self.est_uncond_comm_sum += match_n + 1
            self.hit_records.append(
                (df2_ms, df2_acc + 1, verify_ms_for_len, match_n + 1, lookup_ms, prop.len, prop.matched_n, prop.origin, True)
            )
        else:
            self.est_uncond_ms_sum += df2_ms + lookup_ms
            self.est_uncond_comm_sum += df2_acc + 1
        return match_n

    def to_dict(self) -> dict:
        df2_tok_s = (
            1000.0 * self.est_df2_comm_sum / self.df2_ms_sum if self.df2_ms_sum > 0 else None
        )
        uncond_tok_s = (
            1000.0 * self.est_uncond_comm_sum / self.est_uncond_ms_sum
            if self.est_uncond_ms_sum > 0
            else None
        )
        uncond_gain = (
            (uncond_tok_s / df2_tok_s - 1.0)
            if (uncond_tok_s is not None and df2_tok_s is not None and df2_tok_s > 0)
            else None
        )
        # Expected-rate routed estimate (switch on hit iff overall mean hit comm/ms > df2 comm/ms)
        routed_dict = None
        if self.hit_records and self.hits > 0:
            hit_only = [r for r in self.hit_records if r[8]]
            # By (matched_n >= 4, origin) group, check if group mean committed/verify_ms beats df2_tok_s
            grp_stats: Dict[Tuple[int, str], List[float]] = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
            for df2_ms, df2_c, v_ms, h_c, _, _, mn, orig, _ in hit_only:
                gk = (1 if mn >= 4 else 0, orig)
                grp_stats[gk][0] += h_c
                grp_stats[gk][1] += v_ms
                grp_stats[gk][2] += df2_c
                grp_stats[gk][3] += df2_ms
            adopted_groups = {
                gk for gk, (hc, vms, dc, dms) in grp_stats.items() if vms > 0 and dms > 0 and (hc / vms) > (dc / dms)
            }
            r_ms = 0.0
            r_comm = 0.0
            adopted_hits = 0
            for df2_ms, df2_c, v_ms, h_c, l_ms, _, mn, orig, is_hit in self.hit_records:
                if is_hit and (1 if mn >= 4 else 0, orig) in adopted_groups:
                    r_ms += v_ms + l_ms
                    r_comm += h_c
                    adopted_hits += 1
                else:
                    r_ms += df2_ms + l_ms
                    r_comm += df2_c
            r_tok_s = (1000.0 * r_comm / r_ms) if r_ms > 0 else None
            routed_dict = {
                "note": "OFFLINE_ESTIMATE_ONLY",
                "adopted_hits": adopted_hits,
                "adopt_rate_all_rounds": adopted_hits / self.rounds if self.rounds else 0.0,
                "adopted_groups": [f"n>=4:{k[0]}:{k[1]}" for k in sorted(adopted_groups)],
                "est_tok_s": r_tok_s,
                "est_gain_vs_df2": (r_tok_s / df2_tok_s - 1.0) if (r_tok_s and df2_tok_s) else None,
            }

        cond = []
        for j in range(self.max_k):
            e = self.cond_elig[j]
            m = self.cond_match[j]
            cond.append({"pos": j, "eligible": e, "matched": m, "rate": (m / e) if e > 0 else None})

        by_origin = {}
        for o in ("prompt", "generated", "boundary"):
            oh = self.origin_hits.get(o, 0)
            by_origin[o] = {
                "hits": oh,
                "mean_lcp_on_hit": (self.origin_lcp_sum.get(o, 0) / oh) if oh else None,
                "wins": self.origin_wins.get(o, 0),
                "losses": self.origin_losses.get(o, 0),
            }

        return {
            "name": self.name,
            "is_oracle_upper_bound": self.is_oracle,
            "rounds": self.rounds,
            "hits": self.hits,
            "hit_rate": self.hits / self.rounds if self.rounds else 0.0,
            "cooldown_skipped": self.cooldown_skipped,
            "mean_cand_len_on_hit": self.cand_len_sum / self.hits if self.hits else None,
            "mean_lcp_on_hit": self.lcp_sum / self.hits if self.hits else None,
            "full_reject_rate_on_hit": self.full_rejects / self.hits if self.hits else None,
            "win_rate_on_hit": self.wins / self.hits if self.hits else None,
            "tie_rate_on_hit": self.ties / self.hits if self.hits else None,
            "loss_rate_on_hit": self.losses / self.hits if self.hits else None,
            "df2_mean_acc": self.df2_acc_sum / self.rounds if self.rounds else None,
            "df2_mean_comm": (self.df2_acc_sum / self.rounds + 1.0) if self.rounds else None,
            "mean_lookup_ms": self.lookup_ms_sum / self.rounds if self.rounds else None,
            "cond_accept_by_pos": cond,
            "by_origin": by_origin,
            "offline_estimate_uncond_on_hit": {
                "note": "OFFLINE_ESTIMATE_ONLY",
                "df2_est_tok_s": df2_tok_s,
                "est_tok_s": uncond_tok_s,
                "est_gain_vs_df2": uncond_gain,
            },
            "offline_estimate_expected_rate_routed": routed_dict,
        }


def lookup_verify_ms(cost_table: Optional[Dict[int, float]], cand_len: int) -> Optional[float]:
    if not cost_table or cand_len <= 0:
        return None
    L = cand_len + 1
    if L in cost_table:
        return cost_table[L]
    ks = sorted(cost_table.keys())
    if L <= ks[0]:
        return cost_table[ks[0]]
    if L >= ks[-1]:
        return cost_table[ks[-1]]
    for i in range(len(ks) - 1):
        l0, l1 = ks[i], ks[i + 1]
        if l0 <= L <= l1:
            t = (L - l0) / float(l1 - l0)
            return cost_table[l0] * (1.0 - t) + cost_table[l1] * t
    return None


def parse_cost_table(path: Optional[str], key: Optional[str] = None) -> Optional[Dict[int, float]]:
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if key and isinstance(data, dict) and key in data:
        src = data[key]
    elif "by_L_ms" in data:
        src = data["by_L_ms"]
    else:
        src = data
    out: Dict[int, float] = {}
    for k, v in src.items():
        try:
            L = int(k)
            ms = float(v["median_round_ms"] if isinstance(v, dict) else v)
            out[L] = ms
        except (ValueError, TypeError, KeyError):
            continue
    return out or None


def replay_trace_dir(
    trace_dir: str,
    orders_primary: Sequence[int] = (4, 8, 16, 32),
    orders_alt: Sequence[int] = (2, 4, 8, 16, 32),
    max_k: int = 7,
    cost_table: Optional[Dict[int, float]] = None,
    check_cpp_shadow: bool = True,
) -> dict:
    ts_dir = os.path.join(trace_dir, "token_streams")
    rounds_path = os.path.join(trace_dir, "rounds.jsonl")
    reqs_path = os.path.join(trace_dir, "requests.jsonl")
    if not os.path.isdir(ts_dir) or not os.path.isfile(rounds_path):
        raise FileNotFoundError(f"Missing token_streams/ or rounds.jsonl in {trace_dir}")

    req_meta: Dict[str, dict] = {}
    if os.path.isfile(reqs_path):
        with open(reqs_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                req_meta[obj["request_id"]] = obj

    streams: Dict[str, dict] = {}
    for p in sorted(glob.glob(os.path.join(ts_dir, "*.json"))):
        with open(p, "r", encoding="utf-8") as f:
            obj = json.load(f)
            streams[obj["request_id"]] = obj

    rounds_by_req: Dict[str, List[dict]] = collections.defaultdict(list)
    with open(rounds_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rounds_by_req[r["request_id"]].append(r)

    def make_suite() -> Dict[str, StrategyStats]:
        return {
            "e23b_ngram_full_uncond": StrategyStats("e23b_ngram_full_uncond", False, max_k),
            "e23b_ngram_full_n4c4": StrategyStats("e23b_ngram_full_n4c4", False, max_k),
            "e23c_prompt_only_uncond": StrategyStats("e23c_prompt_only_uncond", False, max_k),
            "e23c_prompt_only_n4c4": StrategyStats("e23c_prompt_only_n4c4", False, max_k),
            "e24_4_8_16_32_top1_cd": StrategyStats("e24_4_8_16_32_top1_cd", False, max_k),
            "e24_4_8_16_32_top1_nocd": StrategyStats("e24_4_8_16_32_top1_nocd", False, max_k),
            "e24_4_8_16_32_oracle3": StrategyStats("e24_4_8_16_32_oracle3", True, max_k),
            "e24_2_4_8_16_32_top1_cd": StrategyStats("e24_2_4_8_16_32_top1_cd", False, max_k),
            "e24_2_4_8_16_32_oracle3": StrategyStats("e24_2_4_8_16_32_oracle3", True, max_k),
        }

    overall = make_suite()
    by_case: Dict[str, Dict[str, StrategyStats]] = collections.defaultdict(make_suite)

    shadow_checks = {"checked_rounds": 0, "mismatches": 0, "by_field": collections.Counter(), "samples": []}
    total_requests = 0
    total_rounds = 0

    for req_id in sorted(rounds_by_req.keys()):
        if req_id not in streams:
            continue
        st = streams[req_id]
        prompt_ids = st["prompt_ids"]
        output_ids = st["output_ids"]
        prompt_len = len(prompt_ids)
        case_id = st.get("case_id", req_id)
        rmeta = req_meta.get(req_id, {})
        evictions = int(rmeta.get("index_evictions", 0))
        rlist = sorted(rounds_by_req[req_id], key=lambda x: x["round_id"])

        eng_pri = DynamicEngramIndex(orders=orders_primary, max_k=max_k)
        eng_pri_nocd = DynamicEngramIndex(orders=orders_primary, max_k=max_k)
        eng_alt = DynamicEngramIndex(orders=orders_alt, max_k=max_k)
        eng_pri.build_from_prompt(prompt_ids)
        eng_pri_nocd.build_from_prompt(prompt_ids)
        eng_alt.build_from_prompt(prompt_ids)

        hist: List[int] = list(prompt_ids)
        total_requests += 1

        for r in rlist:
            pos = int(r["pos"])
            offset = pos - prompt_len
            if offset < 0 or offset >= len(output_ids):
                raise ValueError(f"{req_id} round {r['round_id']}: pos {pos} out of output range (prompt_len={prompt_len}, out={len(output_ids)})")
            if len(hist) != pos:
                raise ValueError(f"{req_id} round {r['round_id']}: causal history len {len(hist)} != pos {pos}")
            anchor = int(r["anchor_id"])
            if output_ids[offset] != anchor:
                raise ValueError(f"{req_id} round {r['round_id']}: anchor {anchor} != output_ids[{offset}]={output_ids[offset]}")

            cur_k = min(int(r["requested_k"]), max_k)
            gt_after = output_ids[offset + 1 :]
            df2_acc = int(r["accepted_prefix"])
            chained_ns = r.get("chained_ns")
            verify_ns = r.get("verify_only_ns")
            if chained_ns is not None:
                df2_ms = float(chained_ns) / 1e6 + float(r.get("commit_host_ns", 0)) / 1e6
            elif verify_ns is not None:
                df2_ms = float(verify_ns) / 1e6 + float(r.get("commit_host_ns", 0)) / 1e6
            else:
                df2_ms = float(r.get("round_wall_ns", 0)) / 1e6
            lookup_ms = float(r.get("lookup_ns", 0)) / 1e6

            p_ng = ngram_lookup_full(hist, anchor, cur_k, 2, 4, 1, prompt_len)
            p_ng4 = ngram_lookup_full(hist, anchor, cur_k, 4, 4, 4, prompt_len)
            p_pr = ngram_lookup_prompt_only(hist, prompt_len, anchor, cur_k, 2, 4, 1)
            p_pr4 = ngram_lookup_prompt_only(hist, prompt_len, anchor, cur_k, 4, 4, 4)

            pri_top3_nocd = eng_pri_nocd.lookup_top3(anchor, cur_k, 3, skip_cooldown=False)
            pri_top3_cd = eng_pri.lookup_top3(anchor, cur_k, 3, skip_cooldown=True)
            pri_cd_skip = (bool(pri_top3_nocd) and not bool(pri_top3_cd))

            alt_top3_nocd = eng_alt.lookup_top3(anchor, cur_k, 3, skip_cooldown=False)
            alt_top3_cd = eng_alt.lookup_top3(anchor, cur_k, 3, skip_cooldown=True)
            alt_cd_skip = (bool(alt_top3_nocd) and not bool(alt_top3_cd))

            # Cross-check against C++ shadow record if present.
            if check_cpp_shadow and "shadow" in r and r["shadow"] is not None:
                sh = r["shadow"]
                shadow_checks["checked_rounds"] += 1
                if not _props_match(sh.get("ngram_full", {}), p_ng):
                    shadow_checks["mismatches"] += 1
                    shadow_checks["by_field"]["ngram_full"] += 1
                    if len(shadow_checks["samples"]) < 5:
                        shadow_checks["samples"].append({"req_id": req_id, "round_id": r["round_id"], "field": "ngram_full", "cpp": sh.get("ngram_full"), "py": p_ng.__dict__})
                if not _props_match(sh.get("ngram_4x4", {}), p_ng4):
                    shadow_checks["mismatches"] += 1
                    shadow_checks["by_field"]["ngram_4x4"] += 1
                if not _props_match(sh.get("prompt_only", {}), p_pr):
                    shadow_checks["mismatches"] += 1
                    shadow_checks["by_field"]["prompt_only"] += 1
                if evictions == 0 and list(orders_primary) == [4, 8, 16, 32]:
                    cpp_eng = sh.get("engram_top3", [])
                    if len(cpp_eng) != len(pri_top3_nocd) or any(
                        not _props_match(cp, pp) for cp, pp in zip(cpp_eng, pri_top3_nocd)
                    ):
                        shadow_checks["mismatches"] += 1
                        shadow_checks["by_field"]["engram_top3"] += 1
                        if len(shadow_checks["samples"]) < 5:
                            shadow_checks["samples"].append({"req_id": req_id, "round_id": r["round_id"], "field": "engram_top3", "cpp": cpp_eng, "py": [p.__dict__ for p in pri_top3_nocd]})

            def pick_oracle(props: Sequence[Proposal]) -> Optional[Proposal]:
                if not props:
                    return None
                return max(props, key=lambda p: (lcp_len(p.tokens, gt_after), p.support, p.last_seen_pos))

            entries_to_record = [
                ("e23b_ngram_full_uncond", p_ng, False),
                ("e23b_ngram_full_n4c4", p_ng4, False),
                ("e23c_prompt_only_uncond", p_pr, False),
                ("e23c_prompt_only_n4c4", p_pr4, False),
                ("e24_4_8_16_32_top1_cd", pri_top3_cd[0] if pri_top3_cd else None, pri_cd_skip),
                ("e24_4_8_16_32_top1_nocd", pri_top3_nocd[0] if pri_top3_nocd else None, False),
                ("e24_4_8_16_32_oracle3", pick_oracle(pri_top3_nocd), False),
                ("e24_2_4_8_16_32_top1_cd", alt_top3_cd[0] if alt_top3_cd else None, alt_cd_skip),
                ("e24_2_4_8_16_32_oracle3", pick_oracle(alt_top3_nocd), False),
            ]
            # Record causal cooldown outcomes using post-commit end_pos.
            committed_kv = int(r["committed_kv"])
            post_end = pos + committed_kv
            for sname, prop, cd_skip in entries_to_record:
                vms = lookup_verify_ms(cost_table, prop.len) if (prop and prop.hit) else None
                overall[sname].add_round(prop, gt_after, df2_acc, df2_ms, lookup_ms, vms, cd_skip)
                by_case[case_id][sname].add_round(prop, gt_after, df2_acc, df2_ms, lookup_ms, vms, cd_skip)

            # Advance causal history strictly with committed inputs: anchor + drafts[0..acc-1].
            committed_toks = [anchor] + [int(t) for t in r["draft_ids"][:df2_acc]]
            if len(committed_toks) != committed_kv:
                raise ValueError(f"{req_id} round {r['round_id']}: committed_toks len {len(committed_toks)} != committed_kv {committed_kv}")

            # Update cooldown state AFTER history advances? No, record_outcome verifies key_start before eviction.
            pri_prop_exec = pri_top3_cd[0] if pri_top3_cd else None
            alt_prop_exec = alt_top3_cd[0] if alt_top3_cd else None
            pri_lcp = lcp_len(pri_prop_exec.tokens, gt_after) if (pri_prop_exec and pri_prop_exec.hit) else -1
            alt_lcp = lcp_len(alt_prop_exec.tokens, gt_after) if (alt_prop_exec and alt_prop_exec.hit) else -1
            for tok in committed_toks:
                hist.append(tok)
                eng_pri.append_token(tok)
                eng_pri_nocd.append_token(tok)
                eng_alt.append_token(tok)
            if pri_prop_exec is not None and pri_lcp >= 0:
                eng_pri.record_outcome(pri_prop_exec, pri_lcp, post_end)
            if alt_prop_exec is not None and alt_lcp >= 0:
                eng_alt.record_outcome(alt_prop_exec, alt_lcp, post_end)
            total_rounds += 1

    def suite_dict(s: Dict[str, StrategyStats]) -> dict:
        out = {k: v.to_dict() for k, v in s.items()}
        for base, ora in [
            ("e24_4_8_16_32_top1_nocd", "e24_4_8_16_32_oracle3"),
            ("e24_2_4_8_16_32_top1_cd", "e24_2_4_8_16_32_oracle3"),
        ]:
            ml1 = out[base]["mean_lcp_on_hit"]
            ml3 = out[ora]["mean_lcp_on_hit"]
            out[ora]["oracle_gap_vs_top1_lcp"] = (ml3 - ml1) if (ml1 is not None and ml3 is not None) else None
        return out

    return {
        "schema_version": "e22.replay.v1",
        "trace_dir": trace_dir,
        "requests": total_requests,
        "rounds": total_rounds,
        "orders_primary": list(orders_primary),
        "orders_alt": list(orders_alt),
        "max_k": max_k,
        "verify_cost_table_ms": cost_table,
        "cpp_shadow_crosscheck": {
            "checked_rounds": shadow_checks["checked_rounds"],
            "mismatches": shadow_checks["mismatches"],
            "by_field": dict(shadow_checks["by_field"]),
            "samples": shadow_checks["samples"],
        },
        "overall": suite_dict(overall),
        "by_case": {cid: suite_dict(suite) for cid, suite in sorted(by_case.items())},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Causal offline replay for WarpGrid Wave 4 E22")
    ap.add_argument("--input", required=True, help="Replay trace directory containing token_streams/ and rounds.jsonl")
    ap.add_argument("--orders", default="4,8,16,32", help="Primary Dynamic Engram orders (comma-separated)")
    ap.add_argument("--orders-alt", default="2,4,8,16,32", help="Alt Dynamic Engram orders (comma-separated)")
    ap.add_argument("--max-k", type=int, default=7)
    ap.add_argument("--verify-cost-json", default=None)
    ap.add_argument("--verify-cost-key", default=None)
    ap.add_argument("--no-cpp-check", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    orders_primary = [int(x.strip()) for x in args.orders.split(",") if x.strip()]
    orders_alt = [int(x.strip()) for x in args.orders_alt.split(",") if x.strip()]
    cost_table = parse_cost_table(args.verify_cost_json, args.verify_cost_key)

    res = replay_trace_dir(
        trace_dir=args.input,
        orders_primary=orders_primary,
        orders_alt=orders_alt,
        max_k=args.max_k,
        cost_table=cost_table,
        check_cpp_shadow=not args.no_cpp_check,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    cc = res["cpp_shadow_crosscheck"]
    print(f"Replay complete: requests={res['requests']} rounds={res['rounds']} cpp_shadow_checked={cc['checked_rounds']} mismatches={cc['mismatches']}")
    return 0 if cc["mismatches"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
