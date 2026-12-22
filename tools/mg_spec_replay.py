#!/usr/bin/env python3
"""Causal offline speculative-lookup & finite-capacity Dynamic Engram replay (Wave 5 W5-B/C).

Uses the persistent C++20 helper `tools/mg_lookup_replay` (linked directly against
`src/models/muse_glimmer/spec_lookup.hpp`) as the finite-capacity reference implementation.
Removes the legacy `evictions == 0` guard so EVERY shadow round is verified against C++
even when eviction occurs.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import statistics
import subprocess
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


def proposal_from_dict(d: Optional[dict]) -> Proposal:
    if not d or not d.get("hit", False):
        return Proposal()
    return Proposal(
        hit=True,
        source=str(d.get("source", "none")),
        matched_n=int(d.get("matched_n", 0)),
        key_start=int(d.get("key_start", -1)),
        cont_pos=int(d.get("cont_pos", -1)),
        avail=int(d.get("avail", 0)),
        len=int(d.get("len", 0)),
        support=int(d.get("support", 0)),
        last_seen_pos=int(d.get("last_seen_pos", -1)),
        origin=str(d.get("origin", "none")),
        cooldown_active=bool(d.get("cooldown_active", False)),
        tokens=[int(t) for t in d.get("tokens", [])],
    )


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
            if all(hist[start + m] == hist[hlen - (n - 1) + m] for m in range(n - 1)):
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
            if all(hist[start + m] == hist[hlen - (n - 1) + m] for m in range(n - 1)):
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
    __slots__ = ("key", "key_end_pos", "last_seen_pos", "cooldown_until_pos", "occ_pos", "consecutive_full_rejects", "trials", "total_accepted", "full_rejects")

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
    """UNBOUNDED Python reference dictionary (use C++ tools/mg_lookup_replay for finite capacity)."""

    def __init__(self, orders: Sequence[int] = (4, 8, 16, 32), max_k: int = 7, ring_capacity: int = 65536,
                 max_occs_per_key: int = K_MAX_OCCS, max_conts: int = K_MAX_CONTS,
                 cooldown_strikes: int = 2, cooldown_tokens: int = 16):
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
            elif p not in e.occ_pos:
                if len(e.occ_pos) < self.max_occs:
                    e.occ_pos.append(p)
                else:
                    e.occ_pos.pop(0)
                    e.occ_pos.append(p)
                e.key_end_pos = p
                e.last_seen_pos = p
        self.ring[p % self.ring_cap] = tok
        self.end_pos = p + 1

    def lookup_top3(self, anchor_tok: int, max_k: int, max_out: int = K_MAX_CONTS, skip_cooldown: bool = False) -> List[Proposal]:
        eff_k = min(max_k, self.max_k, K_MAX_CANDIDATE)
        eff_out = min(max_out, self.max_conts)
        min_valid = self._min_valid()
        for n in self.orders_desc:
            if self.end_pos < n - 1:
                continue
            ps = self.end_pos - (n - 1)
            if ps < min_valid:
                continue
            qkey = tuple(self.ring[(ps + i) % self.ring_cap] for i in range(n - 1)) + (anchor_tok,)
            e = self.entries.get(qkey)
            if e is None or e.key_end_pos < n or e.key_end_pos - n < min_valid:
                continue
            cooled = self.end_pos < e.cooldown_until_pos
            if skip_cooldown and cooled:
                continue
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
                    groups[ctoks] = [1, op, raw_avail]
                else:
                    g[0] += 1
                    if op > g[1]:
                        g[1] = op
                        g[2] = raw_avail
            if not groups:
                continue
            ranked = sorted(groups.items(), key=lambda kv: (-kv[1][0], -kv[1][1], -kv[1][1]))
            return [
                Proposal(
                    hit=True, source="dynamic_engram", matched_n=n, key_start=op - n, cont_pos=op,
                    avail=raw_avail, len=len(ctoks), support=support, last_seen_pos=op,
                    origin=classify_origin(op - n, op + len(ctoks), self.prompt_len),
                    cooldown_active=cooled, tokens=list(ctoks),
                )
                for ctoks, (support, op, raw_avail) in ranked[:eff_out]
            ]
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


def _props_match(cpp_p: dict, ref_p: Proposal) -> bool:
    if bool(cpp_p.get("hit", False)) != ref_p.hit:
        return False
    if not ref_p.hit:
        return True
    return (
        cpp_p.get("matched_n") == ref_p.matched_n
        and cpp_p.get("key_start") == ref_p.key_start
        and cpp_p.get("cont_pos") == ref_p.cont_pos
        and cpp_p.get("len") == ref_p.len
        and cpp_p.get("support") == ref_p.support
        and cpp_p.get("origin") == ref_p.origin
        and cpp_p.get("tokens") == ref_p.tokens
    )


def default_helper_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "mg_lookup_replay")


def ctx_band(kv_len: int) -> str:
    if kv_len < 1024:
        return "<1k"
    if kv_len < 4096:
        return "1k-4k"
    if kv_len < 12288:
        return "4k-12k"
    return ">=12k"


def lookup_verify_ms(cost_table: Optional[dict], cand_len: int, quant: str = "default",
                     layout: str = "default", kv_len: int = 0) -> Tuple[Optional[float], bool]:
    """Return (verify_ms, is_measured). Supports flat {L: ms} and stratified {(q,layout,band): {L: ms}}."""
    if not cost_table or cand_len <= 0:
        return None, False
    L = cand_len + 1
    sub = cost_table
    if "stratified" in cost_table and isinstance(cost_table["stratified"], dict):
        st = cost_table["stratified"]
        band = ctx_band(kv_len)
        for key in (f"{quant}|{layout}|{band}", f"{quant}|default|{band}", f"{quant}|default|default"):
            if key in st:
                sub = st[key]
                break
        else:
            return None, False
    if L in sub:
        return float(sub[L]), True
    ks = sorted(int(k) for k in sub.keys() if isinstance(k, int) or str(k).isdigit())
    if not ks:
        return None, False
    if L < ks[0] or L > ks[-1]:
        return None, False
    for i in range(len(ks) - 1):
        l0, l1 = ks[i], ks[i + 1]
        if l0 <= L <= l1:
            t = (L - l0) / float(l1 - l0)
            return float(sub[l0]) * (1.0 - t) + float(sub[l1]) * t, False
    return None, False


def parse_cost_table(path: Optional[str], key: Optional[str] = None) -> Optional[dict]:
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if key and isinstance(data, dict) and key in data:
        src = data[key]
    elif isinstance(data, dict) and "by_L_ms" in data:
        src = data["by_L_ms"]
    else:
        src = data
    if isinstance(src, dict) and "stratified" in src:
        return src
    out: Dict[int, float] = {}
    for k, v in src.items():
        try:
            L = int(k)
            ms = float(v["median_round_ms"] if isinstance(v, dict) else v)
            out[L] = ms
        except (ValueError, TypeError, KeyError):
            continue
    return out or None


class StrategyStats:
    def __init__(self, name: str, is_oracle: bool = False, max_k: int = 7):
        self.name = name
        self.is_oracle = is_oracle
        self.max_k = max_k
        self.rounds = 0
        self.hits = 0
        self.unmeasured_hits = 0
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
        # (case_group, hit, matched_n, cand_len, support, origin, kv_len, df2_ms, df2_comm, v_ms_or_none, hit_comm, lookup_ms)
        self.records: List[tuple] = []

    def add_round(
        self,
        case_group: str,
        kv_len: int,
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
            self.records.append((case_group, False, 0, 0, 0, "none", kv_len, df2_ms, df2_acc + 1, None, df2_acc + 1, lookup_ms))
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

        for j in range(min(prop.len, self.max_k)):
            if j > match_n or j >= len(gt_after_anchor):
                break
            self.cond_elig[j] += 1
            if prop.tokens[j] == gt_after_anchor[j]:
                self.cond_match[j] += 1

        if verify_ms_for_len is not None:
            self.est_uncond_ms_sum += verify_ms_for_len + lookup_ms
            self.est_uncond_comm_sum += match_n + 1
        else:
            self.unmeasured_hits += 1
            self.est_uncond_ms_sum += df2_ms + lookup_ms
            self.est_uncond_comm_sum += df2_acc + 1
        self.records.append((case_group, True, prop.matched_n, prop.len, prop.support, prop.origin, kv_len,
                             df2_ms, df2_acc + 1, verify_ms_for_len, match_n + 1, lookup_ms))
        return match_n

    def to_dict(self) -> dict:
        df2_tok_s = (1000.0 * self.est_df2_comm_sum / self.df2_ms_sum) if self.df2_ms_sum > 0 else None
        uncond_tok_s = (1000.0 * self.est_uncond_comm_sum / self.est_uncond_ms_sum) if self.est_uncond_ms_sum > 0 else None
        uncond_gain = ((uncond_tok_s / df2_tok_s - 1.0) if (uncond_tok_s and df2_tok_s) else None)
        cond = [{"pos": j, "eligible": self.cond_elig[j], "matched": self.cond_match[j],
                 "rate": (self.cond_match[j] / self.cond_elig[j]) if self.cond_elig[j] > 0 else None}
                for j in range(self.max_k)]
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
            "unmeasured_hits": self.unmeasured_hits,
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
        }


def eval_group_split_thresholds(records: List[tuple]) -> dict:
    """Deterministic group-aware train/val/test threshold sweep using only causal lookup-time features."""
    groups = sorted({r[0] for r in records})
    if len(groups) < 3:
        return {"status": "insufficient_groups", "num_groups": len(groups), "splits": {}}
    # Assign deterministically round-robin across sorted groups: train (~50%), val (~25%), test (~25%)
    assign: Dict[str, str] = {}
    for i, g in enumerate(groups):
        m = i % 4
        assign[g] = "train" if m in (0, 1) else ("val" if m == 2 else "test")

    def eval_rule(split: str, min_n: int, min_sup: int, min_len: int, prompt_only_ok: bool) -> dict:
        ms_df2 = ms_rt = comm_df2 = comm_rt = 0.0
        n_rnd = n_adopt = n_unm = 0
        for grp, is_hit, mn, clen, sup, orig, _kv, d_ms, d_c, v_ms, h_c, l_ms in records:
            if assign[grp] != split:
                continue
            n_rnd += 1
            ms_df2 += d_ms
            comm_df2 += d_c
            eligible = is_hit and mn >= min_n and sup >= min_sup and clen >= min_len and (not prompt_only_ok or orig == "prompt")
            if eligible and v_ms is None:
                n_unm += 1
                eligible = False
            if eligible and v_ms is not None:
                n_adopt += 1
                ms_rt += v_ms + l_ms
                comm_rt += h_c
            else:
                ms_rt += d_ms + l_ms
                comm_rt += d_c
        t_df2 = (1000.0 * comm_df2 / ms_df2) if ms_df2 > 0 else None
        t_rt = (1000.0 * comm_rt / ms_rt) if ms_rt > 0 else None
        gain = (t_rt / t_df2 - 1.0) if (t_df2 and t_rt) else None
        return {"rounds": n_rnd, "adopted": n_adopt, "unmeasured_skipped": n_unm,
                "df2_tok_s": t_df2, "routed_tok_s": t_rt, "est_gain_vs_df2": gain}

    # Candidate rules selected purely from val, evaluated once on test.
    best_rule = (999, 999, 999, True)  # fallback to DF2-only
    best_val_gain = 0.0
    for min_n in (4, 8, 16, 32):
        for min_sup in (1, 2, 3):
            for min_len in (2, 4, 6):
                for p_only in (False, True):
                    vr = eval_rule("val", min_n, min_sup, min_len, p_only)
                    if vr["adopted"] >= 3 and vr["est_gain_vs_df2"] is not None and vr["est_gain_vs_df2"] > best_val_gain:
                        best_val_gain = vr["est_gain_vs_df2"]
                        best_rule = (min_n, min_sup, min_len, p_only)
    return {
        "status": "evaluated",
        "num_groups": len(groups),
        "split_assignment": assign,
        "frozen_rule_from_val": {
            "min_matched_n": best_rule[0],
            "min_support": best_rule[1],
            "min_cand_len": best_rule[2],
            "prompt_only": best_rule[3],
        },
        "train": eval_rule("train", *best_rule),
        "val": eval_rule("val", *best_rule),
        "test": eval_rule("test", *best_rule),
        "note": "OFFLINE_ESTIMATE_ONLY",
    }


def replay_trace_dir(
    trace_dir: str,
    orders_primary: Sequence[int] = (4, 8, 16, 32),
    orders_alt: Sequence[int] = (2, 4, 8, 16, 32),
    max_k: int = 7,
    max_index_bytes: int = 8 * 1024 * 1024,
    ring_capacity: int = 65536,
    cost_table: Optional[dict] = None,
    check_cpp_shadow: bool = True,
    helper_bin: Optional[str] = None,
    unbounded_python_only: bool = False,
) -> dict:
    ts_dir = os.path.join(trace_dir, "token_streams")
    rounds_path = os.path.join(trace_dir, "rounds.jsonl")
    reqs_path = os.path.join(trace_dir, "requests.jsonl")
    if not os.path.isdir(ts_dir) or not os.path.isfile(rounds_path):
        raise FileNotFoundError(f"Missing token_streams/ or rounds.jsonl in {trace_dir}")

    use_cpp = not unbounded_python_only
    if use_cpp:
        hbin = helper_bin or default_helper_path()
        if not os.path.isfile(hbin):
            raise FileNotFoundError(
                f"C++ replay helper not found at {hbin}. Build `make tools/mg_lookup_replay` or pass --unbounded-python-only explicitly."
            )

    req_meta: Dict[str, dict] = {}
    if os.path.isfile(reqs_path):
        with open(reqs_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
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
            if line:
                r = json.loads(line)
                rounds_by_req[r["request_id"]].append(r)

    def make_suite() -> Dict[str, StrategyStats]:
        return {
            "e23b_ngram_full_uncond": StrategyStats("e23b_ngram_full_uncond", False, max_k),
            "e23b_ngram_full_n4c4": StrategyStats("e23b_ngram_full_n4c4", False, max_k),
            "e23c_prompt_only_uncond": StrategyStats("e23c_prompt_only_uncond", False, max_k),
            "e23c_prompt_only_n4c4": StrategyStats("e23c_prompt_only_n4c4", False, max_k),
            "e24_primary_top1_cd": StrategyStats("e24_primary_top1_cd", False, max_k),
            "e24_primary_top1_nocd": StrategyStats("e24_primary_top1_nocd", False, max_k),
            "e24_primary_oracle3": StrategyStats("e24_primary_oracle3", True, max_k),
            "e24_alt_top1_cd": StrategyStats("e24_alt_top1_cd", False, max_k),
            "e24_alt_oracle3": StrategyStats("e24_alt_oracle3", True, max_k),
        }

    overall = make_suite()
    by_case: Dict[str, Dict[str, StrategyStats]] = collections.defaultdict(make_suite)
    shadow_checks = {
        "eligible_rounds": 0,
        "checked_rounds": 0,
        "mismatches": 0,
        "by_field": collections.Counter(),
        "excluded_reasons": collections.Counter(),
        "samples": [],
    }
    engram_stats = {"total_evictions": 0, "evictions_before_first_round": None, "allocated_bytes_max": 0, "entry_capacity": 0,
                    "build_ns_sum": 0, "lookup_ns_all": [], "update_ns_all": []}
    structural_errors: List[str] = []
    total_requests = 0
    total_rounds = 0

    proc: Optional[subprocess.Popen] = None
    try:
        if use_cpp:
            proc = subprocess.Popen(
                [hbin], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, bufsize=1,
            )

        def call_helper(payload: dict) -> dict:
            assert proc is not None and proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
            resp = proc.stdout.readline()
            if not resp:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"mg_lookup_replay exited unexpectedly: {err}")
            obj = json.loads(resp)
            if "error" in obj:
                raise RuntimeError(f"mg_lookup_replay error for {payload.get('request_id')}: {obj['error']}")
            return obj

        for req_id in sorted(rounds_by_req.keys()):
            if req_id not in streams:
                structural_errors.append(f"missing_stream:{req_id}")
                shadow_checks["excluded_reasons"]["missing_stream"] += len(rounds_by_req[req_id])
                continue
            st = streams[req_id]
            prompt_ids = [int(t) for t in st["prompt_ids"]]
            output_ids = [int(t) for t in st["output_ids"]]
            prompt_len = len(prompt_ids)
            case_id = str(st.get("case_id", req_id))
            rlist = rounds_by_req[req_id]
            rids = [int(r["round_id"]) for r in rlist]
            if len(rids) != len(set(rids)):
                structural_errors.append(f"duplicate_round_id:{req_id}")
                continue
            rlist = sorted(rlist, key=lambda x: int(x["round_id"]))

            # Validate causal history and prepare helper payloads
            hist_check: List[int] = list(prompt_ids)
            helper_rounds = []
            for r in rlist:
                pos = int(r["pos"])
                offset = pos - prompt_len
                if offset < 0 or offset >= len(output_ids):
                    raise ValueError(f"{req_id} round {r['round_id']}: pos {pos} out of output range")
                if len(hist_check) != pos:
                    raise ValueError(f"{req_id} round {r['round_id']}: causal history len {len(hist_check)} != pos {pos}")
                anchor = int(r["anchor_id"])
                if output_ids[offset] != anchor:
                    raise ValueError(f"{req_id} round {r['round_id']}: anchor {anchor} != output_ids[{offset}]={output_ids[offset]}")
                acc = int(r["accepted_prefix"])
                committed_kv = int(r["committed_kv"])
                committed_toks = [anchor] + [int(t) for t in r["draft_ids"][:acc]]
                if len(committed_toks) != committed_kv:
                    raise ValueError(f"{req_id} round {r['round_id']}: committed len {len(committed_toks)} != {committed_kv}")
                helper_rounds.append({
                    "round_id": int(r["round_id"]),
                    "pos": pos,
                    "anchor_id": anchor,
                    "requested_k": min(int(r["requested_k"]), max_k),
                    "committed_tokens": committed_toks,
                    "gt_after": output_ids[offset + 1 : offset + 1 + max_k],
                })
                hist_check.extend(committed_toks)

            total_requests += 1
            if use_cpp:
                pri_resp = call_helper({
                    "request_id": req_id, "orders": list(orders_primary), "max_k": max_k,
                    "ring_capacity": ring_capacity, "max_index_bytes": max_index_bytes,
                    "cooldown_strikes": 2, "cooldown_tokens": 16, "eval_ngrams": True,
                    "prompt_ids": prompt_ids, "rounds": helper_rounds,
                })
                alt_resp = call_helper({
                    "request_id": req_id + ":alt", "orders": list(orders_alt), "max_k": max_k,
                    "ring_capacity": ring_capacity, "max_index_bytes": max_index_bytes,
                    "cooldown_strikes": 2, "cooldown_tokens": 16, "eval_ngrams": False,
                    "prompt_ids": prompt_ids, "rounds": helper_rounds,
                })
                engram_stats["total_evictions"] += int(pri_resp.get("evictions", 0))
                engram_stats["allocated_bytes_max"] = max(engram_stats["allocated_bytes_max"], int(pri_resp.get("allocated_bytes", 0)))
                engram_stats["entry_capacity"] = int(pri_resp.get("entry_capacity", 0))
                engram_stats["build_ns_sum"] += int(pri_resp.get("build_ns", 0))
            else:
                eng_pri = DynamicEngramIndex(orders=orders_primary, max_k=max_k, ring_capacity=ring_capacity)
                eng_pri_nocd = DynamicEngramIndex(orders=orders_primary, max_k=max_k, ring_capacity=ring_capacity)
                eng_alt = DynamicEngramIndex(orders=orders_alt, max_k=max_k, ring_capacity=ring_capacity)
                eng_pri.build_from_prompt(prompt_ids)
                eng_pri_nocd.build_from_prompt(prompt_ids)
                eng_alt.build_from_prompt(prompt_ids)
                hist_py = list(prompt_ids)

            for ridx, r in enumerate(rlist):
                pos = int(r["pos"])
                offset = pos - prompt_len
                anchor = int(r["anchor_id"])
                cur_k = min(int(r["requested_k"]), max_k)
                gt_after = output_ids[offset + 1 :]
                df2_acc = int(r["accepted_prefix"])
                chained_ns = r.get("chained_ns")
                verify_ns = r.get("verify_only_ns")
                draft_ns = r.get("draft_ns") or 0
                if chained_ns is not None:
                    df2_ms = float(chained_ns) / 1e6 + float(r.get("commit_host_ns", 0)) / 1e6
                elif verify_ns is not None:
                    # Include draft_ns on non-chained fallback path (W5-C fix)
                    df2_ms = (float(draft_ns) + float(verify_ns) + float(r.get("commit_host_ns", 0))) / 1e6
                else:
                    df2_ms = float(r.get("round_wall_ns", 0)) / 1e6
                lookup_ms = float(r.get("lookup_ns", 0)) / 1e6

                if use_cpp:
                    pr = pri_resp["rounds"][ridx]
                    ar = alt_resp["rounds"][ridx]
                    p_ng = proposal_from_dict(pr.get("ngram_full"))
                    p_ng4 = proposal_from_dict(pr.get("ngram_4x4"))
                    p_pr = proposal_from_dict(pr.get("prompt_only"))
                    p_pr4 = proposal_from_dict(pr.get("prompt_only_4x4"))
                    pri_top3_nocd = [proposal_from_dict(x) for x in pr.get("top3_nocd", [])]
                    pri_top3_cd = [proposal_from_dict(x) for x in pr.get("top3_cd", [])]
                    pri_cd_skip = bool(pr.get("cooldown_skipped", False))
                    alt_top3_nocd = [proposal_from_dict(x) for x in ar.get("top3_nocd", [])]
                    alt_top3_cd = [proposal_from_dict(x) for x in ar.get("top3_cd", [])]
                    alt_cd_skip = bool(ar.get("cooldown_skipped", False))
                    engram_stats["lookup_ns_all"].append(int(pr.get("lookup_ns", 0)))
                    engram_stats["update_ns_all"].append(int(pr.get("update_ns", 0)))
                    if engram_stats["evictions_before_first_round"] is None:
                        engram_stats["evictions_before_first_round"] = int(pr.get("evictions_before", 0))
                else:
                    p_ng = ngram_lookup_full(hist_py, anchor, cur_k, 2, 4, 1, prompt_len)
                    p_ng4 = ngram_lookup_full(hist_py, anchor, cur_k, 4, 4, 4, prompt_len)
                    p_pr = ngram_lookup_prompt_only(hist_py, prompt_len, anchor, cur_k, 2, 4, 1)
                    p_pr4 = ngram_lookup_prompt_only(hist_py, prompt_len, anchor, cur_k, 4, 4, 4)
                    pri_top3_nocd = eng_pri_nocd.lookup_top3(anchor, cur_k, 3, skip_cooldown=False)
                    pri_top3_cd = eng_pri.lookup_top3(anchor, cur_k, 3, skip_cooldown=True)
                    pri_cd_skip = bool(pri_top3_nocd) and not bool(pri_top3_cd)
                    alt_top3_nocd = eng_alt.lookup_top3(anchor, cur_k, 3, skip_cooldown=False)
                    alt_top3_cd = eng_alt.lookup_top3(anchor, cur_k, 3, skip_cooldown=True)
                    alt_cd_skip = bool(alt_top3_nocd) and not bool(alt_top3_cd)
                    ct = helper_rounds[ridx]["committed_tokens"]
                    for tok in ct:
                        hist_py.append(tok)
                        eng_pri.append_token(tok)
                        eng_pri_nocd.append_token(tok)
                        eng_alt.append_token(tok)
                    if pri_top3_cd:
                        eng_pri.record_outcome(pri_top3_cd[0], lcp_len(pri_top3_cd[0].tokens, gt_after), pos + len(ct))
                    if alt_top3_cd:
                        eng_alt.record_outcome(alt_top3_cd[0], lcp_len(alt_top3_cd[0].tokens, gt_after), pos + len(ct))

                # Cross-check EVERY shadow round — NO `evictions == 0` guard!
                if check_cpp_shadow:
                    sh = r.get("shadow")
                    if sh is None:
                        shadow_checks["excluded_reasons"]["no_shadow_record"] += 1
                    else:
                        shadow_checks["eligible_rounds"] += 1
                        shadow_checks["checked_rounds"] += 1
                        if not _props_match(sh.get("ngram_full", {}), p_ng):
                            shadow_checks["mismatches"] += 1
                            shadow_checks["by_field"]["ngram_full"] += 1
                        if not _props_match(sh.get("ngram_4x4", {}), p_ng4):
                            shadow_checks["mismatches"] += 1
                            shadow_checks["by_field"]["ngram_4x4"] += 1
                        if not _props_match(sh.get("prompt_only", {}), p_pr):
                            shadow_checks["mismatches"] += 1
                            shadow_checks["by_field"]["prompt_only"] += 1
                        if list(orders_primary) == [4, 8, 16, 32] and use_cpp:
                            cpp_eng = sh.get("engram_top3", [])
                            if len(cpp_eng) != len(pri_top3_nocd) or any(
                                not _props_match(cp, pp) for cp, pp in zip(cpp_eng, pri_top3_nocd)
                            ):
                                shadow_checks["mismatches"] += 1
                                shadow_checks["by_field"]["engram_top3"] += 1
                                if len(shadow_checks["samples"]) < 5:
                                    shadow_checks["samples"].append({
                                        "req_id": req_id, "round_id": r["round_id"], "field": "engram_top3",
                                        "cpp": cpp_eng, "ref": [p.__dict__ for p in pri_top3_nocd],
                                    })

                def pick_oracle(props: Sequence[Proposal]) -> Optional[Proposal]:
                    if not props:
                        return None
                    return max(props, key=lambda p: (lcp_len(p.tokens, gt_after), p.support, p.last_seen_pos))

                for sname, prop, cd_skip in [
                    ("e23b_ngram_full_uncond", p_ng, False),
                    ("e23b_ngram_full_n4c4", p_ng4, False),
                    ("e23c_prompt_only_uncond", p_pr, False),
                    ("e23c_prompt_only_n4c4", p_pr4, False),
                    ("e24_primary_top1_cd", pri_top3_cd[0] if pri_top3_cd else None, pri_cd_skip),
                    ("e24_primary_top1_nocd", pri_top3_nocd[0] if pri_top3_nocd else None, False),
                    ("e24_primary_oracle3", pick_oracle(pri_top3_nocd), False),
                    ("e24_alt_top1_cd", alt_top3_cd[0] if alt_top3_cd else None, alt_cd_skip),
                    ("e24_alt_oracle3", pick_oracle(alt_top3_nocd), False),
                ]:
                    vms, _meas = lookup_verify_ms(cost_table, prop.len, kv_len=pos) if (prop and prop.hit) else (None, False)
                    overall[sname].add_round(case_id, pos, prop, gt_after, df2_acc, df2_ms, lookup_ms, vms, cd_skip)
                    by_case[case_id][sname].add_round(case_id, pos, prop, gt_after, df2_acc, df2_ms, lookup_ms, vms, cd_skip)
                total_rounds += 1
    finally:
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
            finally:
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()

    def pct(arr: List[int], q: float) -> Optional[float]:
        if not arr:
            return None
        s = sorted(arr)
        return float(s[min(len(s) - 1, int(q * len(s)))])

    def suite_dict(s: Dict[str, StrategyStats]) -> dict:
        out = {k: v.to_dict() for k, v in s.items()}
        for base, ora in [("e24_primary_top1_nocd", "e24_primary_oracle3"), ("e24_alt_top1_cd", "e24_alt_oracle3")]:
            ml1 = out[base]["mean_lcp_on_hit"]
            ml3 = out[ora]["mean_lcp_on_hit"]
            out[ora]["oracle_gap_vs_top1_lcp"] = (ml3 - ml1) if (ml1 is not None and ml3 is not None) else None
        return out

    shadow_status = "unverified"
    if check_cpp_shadow:
        if structural_errors or shadow_checks["mismatches"] > 0 or shadow_checks["checked_rounds"] == 0:
            shadow_status = "failed"
        else:
            shadow_status = "verified"

    return {
        "schema_version": "w5b.replay.v2",
        "reference_mode": "finite_cpp_engram" if use_cpp else "unbounded_python_reference",
        "trace_dir": trace_dir,
        "requests": total_requests,
        "rounds": total_rounds,
        "orders_primary": list(orders_primary),
        "orders_alt": list(orders_alt),
        "max_k": max_k,
        "max_index_bytes": max_index_bytes,
        "ring_capacity": ring_capacity,
        "structural_errors": structural_errors,
        "engram_runtime": {
            "allocated_bytes_max": engram_stats["allocated_bytes_max"],
            "entry_capacity": engram_stats["entry_capacity"],
            "total_evictions": engram_stats["total_evictions"],
            "evictions_before_first_round": engram_stats["evictions_before_first_round"],
            "evictions_per_1k_rounds": (1000.0 * engram_stats["total_evictions"] / total_rounds) if total_rounds else 0.0,
            "build_ms_total": engram_stats["build_ns_sum"] / 1e6,
            "lookup_p50_us": (pct(engram_stats["lookup_ns_all"], 0.5) / 1e3) if engram_stats["lookup_ns_all"] else None,
            "lookup_p95_us": (pct(engram_stats["lookup_ns_all"], 0.95) / 1e3) if engram_stats["lookup_ns_all"] else None,
            "update_p50_us": (pct(engram_stats["update_ns_all"], 0.5) / 1e3) if engram_stats["update_ns_all"] else None,
            "update_p95_us": (pct(engram_stats["update_ns_all"], 0.95) / 1e3) if engram_stats["update_ns_all"] else None,
        },
        "cpp_shadow_crosscheck": {
            "status": shadow_status,
            "eligible_rounds": shadow_checks["eligible_rounds"],
            "checked_rounds": shadow_checks["checked_rounds"],
            "mismatches": shadow_checks["mismatches"],
            "by_field": dict(shadow_checks["by_field"]),
            "excluded_reasons": dict(shadow_checks["excluded_reasons"]),
            "samples": shadow_checks["samples"],
        },
        "group_split_eval_engram": eval_group_split_thresholds(overall["e24_primary_top1_nocd"].records),
        "overall": suite_dict(overall),
        "by_case": {cid: suite_dict(suite) for cid, suite in sorted(by_case.items())},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Causal finite-capacity offline replay for WarpGrid Wave 5 (W5-B/C)")
    ap.add_argument("--input", required=True)
    ap.add_argument("--orders", default="4,8,16,32")
    ap.add_argument("--orders-alt", default="2,4,8,16,32")
    ap.add_argument("--max-k", type=int, default=7)
    ap.add_argument("--max-index-mib", type=int, default=8)
    ap.add_argument("--ring-capacity", type=int, default=65536)
    ap.add_argument("--helper-bin", default=None)
    ap.add_argument("--unbounded-python-only", action="store_true")
    ap.add_argument("--verify-cost-json", default=None)
    ap.add_argument("--verify-cost-key", default=None)
    ap.add_argument("--no-cpp-check", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    res = replay_trace_dir(
        trace_dir=args.input,
        orders_primary=[int(x.strip()) for x in args.orders.split(",") if x.strip()],
        orders_alt=[int(x.strip()) for x in args.orders_alt.split(",") if x.strip()],
        max_k=args.max_k,
        max_index_bytes=args.max_index_mib * 1024 * 1024,
        ring_capacity=args.ring_capacity,
        cost_table=parse_cost_table(args.verify_cost_json, args.verify_cost_key),
        check_cpp_shadow=not args.no_cpp_check,
        helper_bin=args.helper_bin,
        unbounded_python_only=args.unbounded_python_only,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    cc = res["cpp_shadow_crosscheck"]
    print(f"Replay ({res['reference_mode']}): reqs={res['requests']} rounds={res['rounds']} "
          f"evictions={res['engram_runtime']['total_evictions']} shadow={cc['status']} "
          f"checked={cc['checked_rounds']} mismatches={cc['mismatches']}")
    return 0 if (cc["status"] != "failed" and not res["structural_errors"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
