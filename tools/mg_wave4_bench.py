#!/usr/bin/env python3
"""Paired A/B benchmark driver and strict eligibility validator for WarpGrid Muse-Glimmer Wave 5 (W5-A)."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import random
import socket
import statistics
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple


def check_gpu_exclusive(port: int = 18080) -> None:
    res = subprocess.run(["pgrep", "-fl", "warpgrid"], capture_output=True, text=True)
    lines = [
        ln for ln in res.stdout.splitlines()
        if ln.strip() and "mg_wave4_bench" not in ln and "grep" not in ln
    ]
    if lines:
        raise RuntimeError("GPU not exclusive; running warpgrid processes:\n" + "\n".join(lines))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        if s.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is already in use")


def build_isolated_env(
    case_env: Dict[str, Any],
    m_env: Dict[str, Any],
    variant_env: Dict[str, Any],
) -> Tuple[Dict[str, str], List[dict]]:
    """Strip all WARPGRID_* from parent env, then layer defaults -> case -> mode -> variant."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("WARPGRID_")}
    conflicts: List[dict] = []

    # Layer 1: explicit common defaults so baseline never inherits parent lookup/trace state.
    env["WARPGRID_MG_LOOKUP"] = "off"
    env["WARPGRID_MG_LOOKUP_TRACE"] = "off"
    env["WARPGRID_MG_LOOKUP_TRACE_DIR"] = ""

    def apply_layer(layer_name: str, mapping: Dict[str, Any], prior_keys: Dict[str, str], fail_on_conflict: bool = False) -> None:
        for k, v in mapping.items():
            sv = "" if v is None else str(v)
            if k in prior_keys:
                conflicts.append({
                    "key": k,
                    "prior_layer": prior_keys[k],
                    "new_layer": layer_name,
                    "new_value": sv,
                })
                if fail_on_conflict:
                    raise ValueError(f"Env conflict on {k}: set by both {prior_keys[k]} and {layer_name}")
            if v is None:
                env.pop(k, None)
            else:
                env[k] = sv
            prior_keys[k] = layer_name

    seen: Dict[str, str] = {}
    apply_layer("case", case_env, seen, fail_on_conflict=False)
    apply_layer("mode", m_env, seen, fail_on_conflict=False)
    # Fail hard if case env conflicts with explicit --baseline-env-json / --candidate-env-json.
    for k in variant_env:
        if k in case_env:
            raise ValueError(f"Env conflict on {k}: case env conflicts with variant env override")
    apply_layer("variant", variant_env, seen, fail_on_conflict=False)
    return env, conflicts


def build_balanced_schedule(pairs: int, seed: int, case_id: str) -> List[Tuple[str, str]]:
    """Return exact 50/50 AB and BA ordering (for even pairs) deterministically shuffled."""
    if pairs <= 0:
        return []
    n_ab = pairs // 2
    n_ba = pairs - n_ab
    sched: List[Tuple[str, str]] = [("A", "B")] * n_ab + [("B", "A")] * n_ba
    h = hashlib.sha256(f"{seed}:{case_id}".encode("utf-8")).digest()
    local_seed = int.from_bytes(h[:8], "little")
    random.Random(local_seed).shuffle(sched)
    return sched


def is_pos_finite(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(fv) and fv > 0.0


def stratified_bootstrap_ratio_ci(
    pairs_by_case: Dict[str, List[Tuple[float, float]]],
    iters: int = 10000,
    seed: int = 422,
) -> Dict[str, float]:
    """Compute speedup = sum(A)/sum(B) - 1 and time_reduction = 1 - sum(B)/sum(A) with 95% CI."""
    rng = random.Random(seed)
    base_sum = sum(a for ps in pairs_by_case.values() for a, _ in ps)
    cand_sum = sum(b for ps in pairs_by_case.values() for _, b in ps)
    speedup = (base_sum / cand_sum - 1.0) if cand_sum > 0 else 0.0
    time_red = (1.0 - cand_sum / base_sum) if base_sum > 0 else 0.0
    if not pairs_by_case:
        return {
            "point": speedup,
            "ci95_low": speedup,
            "ci95_high": speedup,
            "time_reduction": time_red,
            "time_red_ci95_low": time_red,
            "time_red_ci95_high": time_red,
        }
    samples_sp: List[float] = []
    samples_tr: List[float] = []
    case_lists = list(pairs_by_case.values())
    for _ in range(iters):
        sa = 0.0
        sb = 0.0
        for ps in case_lists:
            n = len(ps)
            for _j in range(n):
                a, b = ps[rng.randrange(n)]
                sa += a
                sb += b
        samples_sp.append((sa / sb - 1.0) if sb > 0 else 0.0)
        samples_tr.append((1.0 - sb / sa) if sa > 0 else 0.0)
    samples_sp.sort()
    samples_tr.sort()
    lo_i = int(0.025 * len(samples_sp))
    hi_i = min(len(samples_sp) - 1, int(0.975 * len(samples_sp)))
    return {
        "point": speedup,
        "ci95_low": samples_sp[lo_i],
        "ci95_high": samples_sp[hi_i],
        "time_reduction": time_red,
        "time_red_ci95_low": samples_tr[lo_i],
        "time_red_ci95_high": samples_tr[hi_i],
    }


def _check_single_side(
    tag: str,
    inv_id: str,
    startups: List[dict],
    trials: List[dict],
    diags: List[dict],
    req_counters: Sequence[str],
    forbid_counters: Sequence[str],
    expected_lookup_req: Optional[str] = None,
    expected_prepack_req: Optional[str] = None,
) -> Tuple[List[str], Optional[dict], Optional[dict], Optional[dict]]:
    reasons: List[str] = []
    if len(startups) != 1:
        reasons.append(f"{tag}:startup_count_{len(startups)}_expected_1")
    if len(trials) != 1:
        reasons.append(f"{tag}:trial_count_{len(trials)}_expected_1")
    if len(diags) != 1:
        reasons.append(f"{tag}:diag_count_{len(diags)}_expected_1")
    st = startups[0] if len(startups) == 1 else None
    tr = trials[0] if len(trials) == 1 else None
    dg = diags[0] if len(diags) == 1 else None
    if not st or not tr or not dg:
        return reasons, st, tr, dg

    if st.get("run_id") != inv_id or tr.get("run_id") != inv_id or dg.get("run_id") != inv_id:
        reasons.append(f"{tag}:run_id_mismatch")
    if not tr.get("prompt_sha256"):
        reasons.append(f"{tag}:empty_prompt_sha256")
    if not tr.get("output_sha256"):
        reasons.append(f"{tag}:empty_output_sha256")
    if not is_pos_finite(tr.get("decode_ms")):
        reasons.append(f"{tag}:invalid_decode_ms")
    if not is_pos_finite(tr.get("ttft_ms")):
        reasons.append(f"{tag}:invalid_ttft_ms")
    if "request_total_ms" in tr and not is_pos_finite(tr.get("request_total_ms")):
        reasons.append(f"{tag}:invalid_request_total_ms")
    if st.get("fallback_reason", "none") not in ("none", "", None):
        reasons.append(f"{tag}:startup_fallback:{st.get('fallback_reason')}")
    if tr.get("fallback_reason", "none") not in ("none", "", None):
        reasons.append(f"{tag}:trial_fallback:{tr.get('fallback_reason')}")

    flags = st.get("flags") or {}
    lreq = flags.get("lookup_req")
    leff = flags.get("lookup_eff")
    if expected_lookup_req is not None and lreq is not None and lreq != expected_lookup_req:
        reasons.append(f"{tag}:lookup_req_{lreq}_ne_{expected_lookup_req}")
    if lreq is not None and leff is not None and lreq != "auto" and lreq != leff:
        reasons.append(f"{tag}:lookup_eff_mismatch:{lreq}!={leff}")

    preq = flags.get("prepack_req")
    peff = flags.get("prepack_eff")
    if expected_prepack_req is not None and preq is not None and preq != expected_prepack_req:
        reasons.append(f"{tag}:prepack_req_{preq}_ne_{expected_prepack_req}")
    if preq is not None and peff is not None and preq != "auto" and preq != peff:
        reasons.append(f"{tag}:prepack_eff_mismatch:{preq}!={peff}")
    if flags.get("prepack_fallback_reason", "none") not in ("none", "", None, "disabled", "active"):
        reasons.append(f"{tag}:prepack_fallback:{flags.get('prepack_fallback_reason')}")

    for cname in req_counters:
        val = dg.get(cname, 0)
        if not isinstance(val, (int, float)) or val <= 0:
            reasons.append(f"{tag}:required_counter_zero:{cname}")
    for cname in forbid_counters:
        val = dg.get(cname, 0)
        if isinstance(val, (int, float)) and val != 0:
            reasons.append(f"{tag}:forbidden_counter_nonzero:{cname}={val}")
    return reasons, st, tr, dg


def _auto_flag_counter_checks(
    fa: dict,
    fb: dict,
    dga: dict,
    dgb: dict,
) -> List[str]:
    """Infer mandatory dispatch-counter checks when an optimization flag differs between A and B."""
    out: List[str] = []

    def _pick(cname_dec: str, cname_all: str) -> str:
        return cname_dec if (cname_dec in dga or cname_dec in dgb) else cname_all

    def _check_toggle(flag_name: str, off_vals: Tuple[str, ...], on_vals: Tuple[str, ...],
                      cname_dec: str, cname_all: str) -> None:
        va = fa.get(flag_name)
        vb = fb.get(flag_name)
        if va is None or vb is None or va == vb:
            return
        va_s, vb_s = str(va), str(vb)
        cname = _pick(cname_dec, cname_all)
        if va_s in off_vals and vb_s in on_vals:
            off_side, off_dg, on_side, on_dg = "A", dga, "B", dgb
        elif vb_s in off_vals and va_s in on_vals:
            off_side, off_dg, on_side, on_dg = "B", dgb, "A", dga
        else:
            return
        ov = off_dg.get(cname, 0)
        nv = on_dg.get(cname, 0)
        if isinstance(ov, (int, float)) and ov != 0:
            out.append(f"{off_side}:auto_forbidden_counter_nonzero:{cname}={ov}")
        if not isinstance(nv, (int, float)) or nv <= 0:
            out.append(f"{on_side}:auto_required_counter_zero:{cname}")

    _check_toggle("qkvg_fused_reduce", ("off",), ("on",),
                  "light_qkvg_fused_reduce_decode_calls", "light_qkvg_fused_reduce_calls")
    _check_toggle("splitk_norm_fusion", ("off",), ("on",),
                  "light_splitk_norm_fused_decode_calls", "light_splitk_norm_fused_calls")
    _check_toggle("tap_norm_fusion", ("off",), ("on",),
                  "light_post_norm_tap_fused_decode_calls", "light_post_norm_tap_fused_calls")
    _check_toggle("int4_subnorm_alu", ("off",), ("on",),
                  "light_int4_subnorm_alu_decode_calls", "light_int4_subnorm_alu_calls")
    _check_toggle("norm_2bar", ("off",), ("on",),
                  "light_norm_2bar_decode_calls", "light_norm_2bar_calls")
    _check_toggle("fast_argmax", ("off",), ("on",),
                  "light_fast_argmax_decode_calls", "light_fast_argmax_calls")

    # A silent fallback can otherwise make both sides look identical.
    for side, flags, diag in (("A", fa, dga), ("B", fb, dgb)):
        if "w8_route_req" not in flags and "w8_route_eff" not in flags:
            continue  # legacy binary
        mode = flags.get("w8_route_eff")
        if mode != flags.get("w8_route_req") or mode not in {"off", "shadow", "suffix", "hybrid", "engram", "cost", "adaptive"}:
            out.append(f"{side}:w8_route_mismatch")
        counts = [diag.get(f"w8_{key}_rounds") for key in ("suffix", "engram", "df2")]
        if any(type(v) is not int or v < 0 for v in counts):
            out.append(f"{side}:w8_invalid_counters")
            continue
        sr, er, dr = counts
        if ((mode in ("off", "shadow") and (sr or er)) or (mode == "off" and dr)
                or (mode in ("suffix", "cost", "adaptive") and er) or (mode == "engram" and sr)):
            out.append(f"{side}:w8_unexpected_dispatch:{mode}")
        if mode != "off" and not sum(counts):
            out.append(f"{side}:w8_no_rounds")

    # E42g: Symmetrically validate nvfp4_fast_alu counter invariants on BOTH sides (A and B)
    # regardless of comparison direction (off/v1/v2/v3).
    def _norm_nvfp4_alu(val: object) -> Optional[str]:
        if val is None:
            return None
        s = str(val).strip().lower()
        if s in ("0", "off"):
            return "off"
        if s in ("1", "on", "v1"):
            return "v1"
        if s in ("2", "v2"):
            return "v2"
        if s in ("3", "v3"):
            return "v3"
        return s

    def _check_cnt_valid(side: str, dg: dict, key: str) -> Tuple[Optional[int], bool]:
        if key not in dg:
            out.append(f"{side}:missing_required_counter:{key}")
            return None, False
        raw = dg[key]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
            out.append(f"{side}:invalid_counter:{key}={raw!r}")
            return None, False
        if raw < 0:
            out.append(f"{side}:negative_counter:{key}={raw}")
            return None, False
        return int(raw), True

    na = _norm_nvfp4_alu(fa.get("nvfp4_fast_alu"))
    nb = _norm_nvfp4_alu(fb.get("nvfp4_fast_alu"))
    if na is not None and nb is not None and na != nb:
        c_dec = "light_nvfp4_fast_alu_decode_calls"
        c_all = "light_nvfp4_fast_alu_calls"
        v2_dec = "light_nvfp4_alu_v2_decode_calls"
        v2_all = "light_nvfp4_alu_v2_calls"
        v3_dec = "light_nvfp4_alu_v3_decode_calls"
        v3_all = "light_nvfp4_alu_v3_calls"
        for side, mode_s, dg in (("A", na, dga), ("B", nb, dgb)):
            if mode_s not in ("off", "v1", "v2", "v3"):
                out.append(f"{side}:unknown_nvfp4_fast_alu_mode:{mode_s}")
                continue
            cv, cok = _check_cnt_valid(side, dg, c_dec)
            v2v, v2ok = _check_cnt_valid(side, dg, v2_dec)
            v3v, v3ok = True, True
            if v3_dec in dg or mode_s == "v3":
                v3v, v3ok = _check_cnt_valid(side, dg, v3_dec)
            else:
                v3v = 0
            # Reject prefill-only counts (total > 0 while decode == 0)
            for dk, ak in ((c_dec, c_all), (v2_dec, v2_all), (v3_dec, v3_all)):
                if ak in dg and dk in dg:
                    tv, tok_t = _check_cnt_valid(side, dg, ak)
                    dv = dg.get(dk)
                    if tok_t and isinstance(dv, (int, float)) and not isinstance(dv, bool) and dv == 0 and (tv or 0) > 0:
                        out.append(f"{side}:prefill_only_counter:{ak}={tv},{dk}=0")
            if not (cok and v2ok and v3ok):
                continue
            assert cv is not None and v2v is not None and v3v is not None
            if mode_s == "off":
                if cv != 0:
                    out.append(f"{side}:auto_forbidden_counter_nonzero:{c_dec}={cv}")
                if v2v != 0:
                    out.append(f"{side}:auto_forbidden_counter_nonzero:{v2_dec}={v2v}")
                if v3v != 0:
                    out.append(f"{side}:auto_forbidden_counter_nonzero:{v3_dec}={v3v}")
            elif mode_s == "v1":
                if cv <= 0:
                    out.append(f"{side}:auto_required_counter_zero:{c_dec}")
                if v2v != 0:
                    out.append(f"{side}:auto_forbidden_counter_nonzero:{v2_dec}={v2v}")
                if v3v != 0:
                    out.append(f"{side}:auto_forbidden_counter_nonzero:{v3_dec}={v3v}")
            elif mode_s == "v2":
                if cv <= 0:
                    out.append(f"{side}:auto_required_counter_zero:{c_dec}")
                if v2v <= 0:
                    out.append(f"{side}:auto_required_counter_zero:{v2_dec}")
                elif v2v > cv:
                    out.append(f"{side}:counter_exceeds_common:{v2_dec}={v2v}>{c_dec}={cv}")
                if v3v != 0:
                    out.append(f"{side}:auto_forbidden_counter_nonzero:{v3_dec}={v3v}")
            elif mode_s == "v3":
                if cv <= 0:
                    out.append(f"{side}:auto_required_counter_zero:{c_dec}")
                if v2v != 0:
                    out.append(f"{side}:auto_forbidden_counter_nonzero:{v2_dec}={v2v}")
                if v3v <= 0:
                    out.append(f"{side}:auto_required_counter_zero:{v3_dec}")
                elif v3v > cv:
                    out.append(f"{side}:counter_exceeds_common:{v3_dec}={v3v}>{c_dec}={cv}")

    pa, pb = fa.get("prepack_eff"), fb.get("prepack_eff")
    if pa is not None and pb is not None and str(pa) != str(pb):
        def _pp_sum(dg: dict) -> float:
            return float(dg.get("light_prepack_gate_up_calls", 0) or 0) + \
                   float(dg.get("light_prepack_linear_calls", 0) or 0) + \
                   float(dg.get("light_prepack_qkvg_calls", 0) or 0)
        if str(pa) == "off":
            off_side, off_val, on_side, on_val = "A", _pp_sum(dga), "B", _pp_sum(dgb)
        elif str(pb) == "off":
            off_side, off_val, on_side, on_val = "B", _pp_sum(dgb), "A", _pp_sum(dga)
        else:
            off_side = ""
        if off_side:
            if off_val != 0:
                out.append(f"{off_side}:auto_forbidden_counter_nonzero:prepack_calls={int(off_val)}")
            if on_val <= 0:
                out.append(f"{on_side}:auto_required_counter_zero:prepack_calls")
    return out


def evaluate_ab_run(
    mode: str,
    cases_meta: List[dict],
    invocations: List[dict],
    rows: List[dict],
    seed: int = 422,
    bootstrap_iters: int = 10000,
    require_candidate_counters: Sequence[str] = (),
    forbid_baseline_counters: Sequence[str] = (),
    expected_baseline_lookup: Optional[str] = None,
    expected_candidate_lookup: Optional[str] = None,
    expected_baseline_prepack: Optional[str] = None,
    expected_candidate_prepack: Optional[str] = None,
) -> Tuple[dict, List[dict]]:
    """Validate all rows strictly before aggregation.

    Returns (summary_dict, verdicts_list). When any required pair/case fails,
    summary['eligible'] is False and summary['official_speedup'] is None.
    """
    by_rid_type: Dict[str, Dict[str, List[dict]]] = {}
    for obj in rows:
        rid = str(obj.get("run_id", ""))
        rt = str(obj.get("type", ""))
        by_rid_type.setdefault(rid, {}).setdefault(rt, []).append(obj)

    case_map = {c["case_id"]: c for c in cases_meta}
    inv_by_case_pair: Dict[Tuple[str, int], Dict[str, dict]] = {}
    for inv in invocations:
        key = (inv["case_id"], int(inv["pair_id"]))
        inv_by_case_pair.setdefault(key, {})[inv["tag"]] = inv

    verdicts: List[dict] = []
    valid_dec_by_case: Dict[str, List[Tuple[float, float]]] = {}
    valid_req_by_case: Dict[str, List[Tuple[float, float]]] = {}
    quant_by_case: Dict[str, str] = {}
    case_artifact_sig: Dict[str, tuple] = {}
    case_stats_meta: Dict[str, dict] = {}
    all_eligible = True
    global_failures: List[str] = []

    # Check for unexpected/stale run_ids not in invocations.
    known_rids = {inv["inv_id"] for inv in invocations}
    stale_rids = sorted(rid for rid in by_rid_type if rid not in known_rids)
    if stale_rids:
        all_eligible = False
        global_failures.append(f"stale_run_ids:{len(stale_rids)}")

    for (cid, pid) in sorted(inv_by_case_pair.keys()):
        cmeta = case_map.get(cid, {"case_id": cid, "bench_tokens": 256})
        correctness_only = bool(cmeta.get("correctness_only_eos", False))
        expected_btoks = int(cmeta.get("bench_tokens", 256))
        pair_invs = inv_by_case_pair[(cid, pid)]
        reasons: List[str] = []
        if "A" not in pair_invs or "B" not in pair_invs:
            reasons.append("missing_pair_variant")
            all_eligible = False
            verdicts.append({"case_id": cid, "pair_id": pid, "eligible": False, "reasons": reasons})
            continue

        ia, ib = pair_invs["A"], pair_invs["B"]
        ra_rows = by_rid_type.get(ia["inv_id"], {})
        rb_rows = by_rid_type.get(ib["inv_id"], {})

        ra_r, sta, tra, dga = _check_single_side(
            "A", ia["inv_id"],
            ra_rows.get("startup", []), ra_rows.get("trial", []), ra_rows.get("diag", []),
            req_counters=(), forbid_counters=forbid_baseline_counters,
            expected_lookup_req=expected_baseline_lookup,
            expected_prepack_req=expected_baseline_prepack,
        )
        rb_r, stb, trb, dgb = _check_single_side(
            "B", ib["inv_id"],
            rb_rows.get("startup", []), rb_rows.get("trial", []), rb_rows.get("diag", []),
            req_counters=require_candidate_counters, forbid_counters=(),
            expected_lookup_req=expected_candidate_lookup,
            expected_prepack_req=expected_candidate_prepack,
        )
        reasons.extend(ra_r)
        reasons.extend(rb_r)

        if sta and stb and tra and trb:
            fa, fb = sta.get("flags") or {}, stb.get("flags") or {}
            for fld in ("quant_format", "opt_profile", "draft_k", "max_seq_len", "max_slots"):
                if fa.get(fld) != fb.get(fld):
                    reasons.append(f"flag_mismatch:{fld}:{fa.get(fld)}!={fb.get(fld)}")
            for fld in ("model_revision", "assistant_revision"):
                if sta.get(fld) != stb.get(fld):
                    reasons.append(f"artifact_mismatch:{fld}")
            for fld in ("model_fingerprint", "assistant_fingerprint", "tokenizer_revision"):
                va, vb = sta.get(fld), stb.get(fld)
                if (va is not None or vb is not None) and va != vb:
                    reasons.append(f"artifact_mismatch:{fld}")
            reasons.extend(_auto_flag_counter_checks(fa, fb, dga, dgb))
            if tra.get("prompt_sha256") != trb.get("prompt_sha256") or tra.get("prompt_tokens") != trb.get("prompt_tokens"):
                pass  # checked immediately below
            art_sig = (
                str(fa.get("quant_format", "unknown")),
                sta.get("model_revision"),
                sta.get("assistant_revision"),
                json.dumps(sta.get("model_fingerprint"), sort_keys=True) if sta.get("model_fingerprint") is not None else None,
                json.dumps(sta.get("assistant_fingerprint"), sort_keys=True) if sta.get("assistant_fingerprint") is not None else None,
                sta.get("tokenizer_revision"),
            )
            if cid not in case_artifact_sig:
                case_artifact_sig[cid] = art_sig
            elif case_artifact_sig[cid] != art_sig:
                reasons.append("cross_pair_artifact_mismatch")
            for fld in ("prompt_sha256", "prompt_tokens"):
                if tra.get(fld) != trb.get(fld):
                    reasons.append(f"prompt_mismatch:{fld}")
            if tra.get("output_sha256") != trb.get("output_sha256"):
                reasons.append("output_sha256_mismatch")
            if tra.get("emitted") != trb.get("emitted"):
                reasons.append(f"emitted_mismatch:{tra.get('emitted')}!={trb.get('emitted')}")
            if tra.get("stop_reason") != trb.get("stop_reason"):
                reasons.append(f"stop_reason_mismatch:{tra.get('stop_reason')}!={trb.get('stop_reason')}")
            if not correctness_only:
                if tra.get("stop_reason") == "eos" or trb.get("stop_reason") == "eos":
                    reasons.append("unexpected_short_eos")
                elif tra.get("stop_reason") == "length" and tra.get("emitted") != expected_btoks - 1:
                    reasons.append(f"unexpected_emitted_len:{tra.get('emitted')}!={expected_btoks - 1}")

            qf = str(fa.get("quant_format", "unknown"))
            quant_by_case[cid] = qf
            cm = case_stats_meta.setdefault(cid, {
                "quant_format": qf,
                "correctness_only_eos": correctness_only,
                "a_dec": [], "b_dec": [], "a_req": [], "b_req": [],
                "a_ttft": [], "b_ttft": [],
                "a_emit": [], "b_emit": [], "a_rnd": [], "b_rnd": [],
                "a_acc": [], "b_acc": [],
                "total_pairs": 0, "valid_pairs": 0, "sha_ok": 0,
                "prepack_bytes_b": 0, "prepack_ms_b": 0.0,
            })
            cm["total_pairs"] += 1
            if tra.get("output_sha256") == trb.get("output_sha256") and tra.get("output_sha256"):
                cm["sha_ok"] += 1
            if not reasons:
                cm["valid_pairs"] += 1
                cm["a_dec"].append(float(tra["decode_ms"]))
                cm["b_dec"].append(float(trb["decode_ms"]))
                a_rq = float(tra.get("request_total_ms", tra.get("wall_ms", tra["decode_ms"])))
                b_rq = float(trb.get("request_total_ms", trb.get("wall_ms", trb["decode_ms"])))
                cm["a_req"].append(a_rq)
                cm["b_req"].append(b_rq)
                cm["a_ttft"].append(float(tra["ttft_ms"]))
                cm["b_ttft"].append(float(trb["ttft_ms"]))
                cm["a_emit"].append(int(tra["emitted"]))
                cm["b_emit"].append(int(trb["emitted"]))
                cm["a_rnd"].append(int(tra.get("spec_rounds", 0)))
                cm["b_rnd"].append(int(trb.get("spec_rounds", 0)))
                cm["a_acc"].append(float(tra.get("mean_accepted", 0.0)))
                cm["b_acc"].append(float(trb.get("mean_accepted", 0.0)))
                cm["prepack_bytes_b"] = max(cm["prepack_bytes_b"], int(fb.get("prepack_bytes", 0) or 0))
                cm["prepack_ms_b"] = max(cm["prepack_ms_b"], float(fb.get("prepack_ms", 0.0) or 0.0))
                if not correctness_only:
                    valid_dec_by_case.setdefault(cid, []).append((float(tra["decode_ms"]), float(trb["decode_ms"])))
                    valid_req_by_case.setdefault(cid, []).append((a_rq, b_rq))

        pair_ok = (len(reasons) == 0)
        if not pair_ok:
            all_eligible = False
        verdicts.append({
            "case_id": cid,
            "pair_id": pid,
            "inv_id_a": ia["inv_id"],
            "inv_id_b": ib["inv_id"],
            "eligible": pair_ok,
            "correctness_only_eos": correctness_only,
            "reasons": reasons,
        })

    by_case_ref: Dict[str, dict] = {}
    dec_by_quant: Dict[str, Dict[str, List[Tuple[float, float]]]] = {}
    req_by_quant: Dict[str, Dict[str, List[Tuple[float, float]]]] = {}
    for cid, cm in sorted(case_stats_meta.items()):
        if cm["valid_pairs"] == 0:
            by_case_ref[cid] = {
                "quant_format": cm["quant_format"],
                "sha_match": f"{cm['sha_ok']}/{cm['total_pairs']}",
                "valid_pairs": f"0/{cm['total_pairs']}",
                "correctness_only_eos": cm["correctness_only_eos"],
            }
            continue
        cps_d = list(zip(cm["a_dec"], cm["b_dec"]))
        cps_r = list(zip(cm["a_req"], cm["b_req"]))
        ci_d = stratified_bootstrap_ratio_ci({cid: cps_d}, iters=bootstrap_iters, seed=seed)
        ci_r = stratified_bootstrap_ratio_ci({cid: cps_r}, iters=bootstrap_iters, seed=seed)
        a_tps = sum(cm["a_emit"]) / (sum(cm["a_dec"]) / 1000.0)
        b_tps = sum(cm["b_emit"]) / (sum(cm["b_dec"]) / 1000.0)
        a_mpr = (sum(cm["a_dec"]) / sum(cm["a_rnd"])) if sum(cm["a_rnd"]) else None
        b_mpr = (sum(cm["b_dec"]) / sum(cm["b_rnd"])) if sum(cm["b_rnd"]) else None
        by_case_ref[cid] = {
            "quant_format": cm["quant_format"],
            "correctness_only_eos": cm["correctness_only_eos"],
            "sha_match": f"{cm['sha_ok']}/{cm['total_pairs']}",
            "valid_pairs": f"{cm['valid_pairs']}/{cm['total_pairs']}",
            "base_tok_s": a_tps,
            "cand_tok_s": b_tps,
            "base_median_decode_ms": statistics.median(cm["a_dec"]),
            "cand_median_decode_ms": statistics.median(cm["b_dec"]),
            "base_median_ttft_ms": statistics.median(cm["a_ttft"]),
            "cand_median_ttft_ms": statistics.median(cm["b_ttft"]),
            "base_median_request_total_ms": statistics.median(cm["a_req"]),
            "cand_median_request_total_ms": statistics.median(cm["b_req"]),
            "base_ms_per_rnd": a_mpr,
            "cand_ms_per_rnd": b_mpr,
            "base_mean_acc": statistics.mean(cm["a_acc"]),
            "cand_mean_acc": statistics.mean(cm["b_acc"]),
            "prepack_bytes_b": cm["prepack_bytes_b"],
            "prepack_ms_b": cm["prepack_ms_b"],
            "speedup": ci_d["point"],
            "ci95_low": ci_d["ci95_low"],
            "ci95_high": ci_d["ci95_high"],
            "time_reduction": ci_d["time_reduction"],
            "request_total_speedup": ci_r["point"],
            "request_total_ci95_low": ci_r["ci95_low"],
            "request_total_ci95_high": ci_r["ci95_high"],
        }
        if not cm["correctness_only_eos"]:
            qf = cm["quant_format"]
            dec_by_quant.setdefault(qf, {})[cid] = cps_d
            req_by_quant.setdefault(qf, {})[cid] = cps_r

    pooled_by_quant: Dict[str, dict] = {}
    for qf in sorted(dec_by_quant.keys()):
        pooled_by_quant[qf] = {
            "decode": stratified_bootstrap_ratio_ci(dec_by_quant[qf], iters=bootstrap_iters, seed=seed),
            "request_total": stratified_bootstrap_ratio_ci(req_by_quant[qf], iters=bootstrap_iters, seed=seed),
        }

    # Only report single official_speedup when all cases are eligible and share one quant format.
    official_sp: Optional[float] = None
    official_tr: Optional[float] = None
    official_ci: Optional[dict] = None
    if all_eligible and len(dec_by_quant) == 1:
        qf_only = next(iter(dec_by_quant.keys()))
        official_ci = pooled_by_quant[qf_only]["decode"]
        official_sp = official_ci["point"]
        official_tr = official_ci["time_reduction"]

    summary = {
        "mode": mode,
        "eligible": all_eligible,
        "global_failures": global_failures,
        "official_speedup": official_sp,
        "official_time_reduction": official_tr,
        "official_decode_ci": official_ci,
        "pooled_by_quant": pooled_by_quant if all_eligible else None,
        "by_case": by_case_ref if all_eligible else None,
        "passing_only_reference": {
            "pooled_by_quant": pooled_by_quant,
            "by_case": by_case_ref,
        },
        "pairs_total": len(verdicts),
        "pairs_passed": sum(1 for v in verdicts if v["eligible"]),
        "pairs_failed": sum(1 for v in verdicts if not v["eligible"]),
    }
    return summary, verdicts


def run_single(
    binary: str,
    case: dict,
    variant: str,
    pair_id: int,
    inv_id: str,
    warmup: int,
    jsonl_path: str,
    m_env: Dict[str, str],
    variant_env: Dict[str, Any],
) -> Tuple[int, List[dict], str]:
    env, conflicts = build_isolated_env(case.get("env", {}), m_env, variant_env)
    cmd = [binary]
    cmd.extend(case["args"])
    draft_k = case.get("draft_k", 7)
    if "--draft-k" not in cmd and draft_k is not None:
        cmd.extend(["--draft-k", str(draft_k)])
    cmd.extend([
        "--bench",
        "--bench-tokens", str(case.get("bench_tokens", 256)),
        "--bench-warmup", str(warmup),
        "--bench-repeats", "1",
        "--bench-run-id", inv_id,
        "--bench-pair-id", str(pair_id),
        "--bench-case-id", case["case_id"],
        "--bench-variant", variant,
        "--bench-jsonl", jsonl_path,
    ])
    if "prompt_file" in case:
        cmd.extend(["--prompt-file", case["prompt_file"]])
    elif "prompt" in case:
        cmd.extend(["--prompt", case["prompt"]])

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    return proc.returncode, conflicts, proc.stderr[-1500:]


def mode_env(mode: str, trace_dir: Optional[str]) -> Dict[str, str]:
    if mode == "off":
        return {"WARPGRID_MG_LOOKUP": "off", "WARPGRID_MG_LOOKUP_TRACE": "off", "WARPGRID_MG_LOOKUP_TRACE_DIR": ""}
    if mode == "shadow":
        env = {"WARPGRID_MG_LOOKUP": "shadow", "WARPGRID_MG_LOOKUP_TRACE": "summary"}
        if trace_dir:
            env["WARPGRID_MG_LOOKUP_TRACE_DIR"] = trace_dir
        return env
    if mode in ("prompt", "dynamic", "hybrid"):
        env = {"WARPGRID_MG_LOOKUP": mode, "WARPGRID_MG_LOOKUP_TRACE": "summary"}
        if trace_dir:
            env["WARPGRID_MG_LOOKUP_TRACE_DIR"] = trace_dir
        return env
    raise ValueError(f"Unknown mode: {mode}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Paired A/B benchmark driver for WarpGrid Wave 5 (W5-A)")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--modes", default="off")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--pairs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=422)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline-env-json", default="{}")
    ap.add_argument("--candidate-env-json", default="{}")
    ap.add_argument("--require-candidate-counter", action="append", default=[])
    ap.add_argument("--forbid-baseline-counter", action="append", default=[])
    ap.add_argument("--allow-existing-out", action="store_true")
    ap.add_argument("--skip-gpu-check", action="store_true")
    args = ap.parse_args()

    baseline_env = json.loads(args.baseline_env_json)
    candidate_env = json.loads(args.candidate_env_json)
    if not isinstance(baseline_env, dict) or not isinstance(candidate_env, dict):
        raise ValueError("--baseline-env-json and --candidate-env-json must be JSON objects")

    if not args.skip_gpu_check:
        check_gpu_exclusive(18080)

    if os.path.exists(args.out) and not args.allow_existing_out:
        existing = [
            f for f in os.listdir(args.out)
            if f in ("manifest.json", "summary.json", "verdicts.jsonl") or f.startswith("ab_")
        ]
        if existing:
            raise RuntimeError(f"Output dir {args.out} already contains run artifacts ({existing}); use a new directory or --allow-existing-out")
    os.makedirs(args.out, exist_ok=True)

    with open(args.cases, "r", encoding="utf-8") as f:
        cases = json.load(f)
    if isinstance(cases, dict):
        cases = cases["cases"]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    session_run_id = f"w5-{ts}-{os.getpid()}"
    manifest = {
        "schema_version": "w5a.manifest.v1",
        "session_run_id": session_run_id,
        "baseline_bin": os.path.abspath(args.baseline),
        "candidate_bin": os.path.abspath(args.candidate),
        "cases_file": os.path.abspath(args.cases),
        "modes": modes,
        "pairs": args.pairs,
        "warmup": args.warmup,
        "seed": args.seed,
        "baseline_env": baseline_env,
        "candidate_env": candidate_env,
        "require_candidate_counters": args.require_candidate_counter,
        "forbid_baseline_counters": args.forbid_baseline_counter,
        "command": sys.argv,
        "conflicts": [],
    }

    results_by_mode: Dict[str, dict] = {}
    all_verdicts: List[dict] = []
    any_failed = False

    for mode in modes:
        jsonl_path = os.path.join(args.out, f"ab_{mode}.jsonl")
        if os.path.exists(jsonl_path):
            os.remove(jsonl_path)
        trace_dir = os.path.join(args.out, f"trace_{mode}") if mode != "off" else None
        invocations: List[dict] = []
        run_failures: List[str] = []

        for case in cases:
            cid = case["case_id"]
            sched = build_balanced_schedule(args.pairs, args.seed, f"{mode}:{cid}")
            for pid, order in enumerate(sched):
                for tag in order:
                    bp = args.baseline if tag == "A" else args.candidate
                    venv = baseline_env if tag == "A" else candidate_env
                    menv = mode_env("off", None) if tag == "A" else mode_env(mode, trace_dir)
                    inv_id = f"{session_run_id}_{mode}_{cid}_p{pid:03d}_{tag}"
                    rc, conflicts, err_tail = run_single(
                        bp, case, f"{tag}_{mode}", pid, inv_id, args.warmup, jsonl_path, menv, venv
                    )
                    if conflicts:
                        manifest["conflicts"].extend([{"inv_id": inv_id, **c} for c in conflicts])
                    invocations.append({"case_id": cid, "pair_id": pid, "tag": tag, "inv_id": inv_id, "rc": rc})
                    if rc != 0:
                        run_failures.append(f"{inv_id}:rc={rc}:{err_tail.strip()[:200]}")

        rows: List[dict] = []
        if os.path.exists(jsonl_path):
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))

        exp_a_lookup = baseline_env.get("WARPGRID_MG_LOOKUP", "off")
        exp_b_lookup = candidate_env.get("WARPGRID_MG_LOOKUP", mode_env(mode, None).get("WARPGRID_MG_LOOKUP", "off"))
        exp_a_pp = baseline_env.get("WARPGRID_MG_PREPACK")
        exp_b_pp = candidate_env.get("WARPGRID_MG_PREPACK")
        summary, verdicts = evaluate_ab_run(
            mode=mode,
            cases_meta=cases,
            invocations=invocations,
            rows=rows,
            seed=args.seed,
            bootstrap_iters=10000,
            require_candidate_counters=args.require_candidate_counter,
            forbid_baseline_counters=args.forbid_baseline_counter,
            expected_baseline_lookup=exp_a_lookup,
            expected_candidate_lookup=exp_b_lookup,
            expected_baseline_prepack=exp_a_pp,
            expected_candidate_prepack=exp_b_pp,
        )
        if run_failures:
            summary["eligible"] = False
            summary["official_speedup"] = None
            summary["official_time_reduction"] = None
            summary["pooled_by_quant"] = None
            summary["by_case"] = None
            summary["global_failures"].extend(run_failures)
        if not summary["eligible"]:
            any_failed = True
        results_by_mode[mode] = summary
        for v in verdicts:
            v["mode"] = mode
            all_verdicts.append(v)

    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(args.out, "verdicts.jsonl"), "w", encoding="utf-8") as f:
        for v in all_verdicts:
            f.write(json.dumps(v) + "\n")
    out_json = os.path.join(args.out, "summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "schema_version": "w5a.summary.v1",
            "session_run_id": session_run_id,
            "eligible": not any_failed,
            "modes": results_by_mode,
            "seed": args.seed,
            "pairs": args.pairs,
            "warmup": args.warmup,
        }, f, indent=2)
    print(f"Wrote {out_json} (eligible={not any_failed})")
    return 0 if not any_failed else 2


if __name__ == "__main__":
    raise SystemExit(main())
