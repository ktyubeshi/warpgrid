"""CPU checks for snapshot partition and pair attribution."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import mg_wave17_snapshots as snap


def result(n, hit=0, number=1, *, lcp=None, cuts=None, ds=True):
    c = dict(req=number, slot=0, committed=0, hwm=0, lcp=hit if lcp is None else lcp, hit=hit,
             ds_start=max(0, hit-2048) if ds and hit else -1, ds_end=hit if ds else 0,
             source="snapshot" if hit else "none", reason="ok" if hit else "cold")
    row = dict(slot=0, req=number, prompt_count=n, cached=hit, cache=c, spec_steps=int(ds),
               generated=4, finish="length", prompt_sha256=f"p{n}", ids_sha256="a", content_sha256="b",
               reasoning_content_sha256="c", logits=dict(sha256="d", argmax=3))
    cuts = snap.checkpoints(n, hit) if cuts is None else cuts
    trace = [dict(req=number, slot=0, pos=p, rows=k, prompt=n, hit=hit, cut=0, checkpoint=cp, encoder=0)
             for p, k, cp in snap.expected(n, hit, cuts)]
    return row, trace


class TestSnapshots(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(chunks="stock", snapshot_reuse="stock", snapshots="auto", dflash2=True,
                                    layouts=["full", "window"], strict_logits=False)
        self.seed, parts = result(679)
        snap.certify(self.seed, parts, self.args)
        self.warm, self.parts = result(615, 576, 2)
        self.cold, parts = result(615)
        snap.certify(self.cold, parts, self.args)

    def test_shortened_snapshot_prefix(self):
        snap.certify(self.warm, self.parts, self.args, self.seed, 612)
        self.assertEqual(self.seed["cuts"], [128, 576, 640])
        self.assertEqual(self.warm["effective_rows"], [128, 448, 39])
        self.assertEqual(self.cold["effective_rows"], [64, 64, 384, 64, 39])
        self.assertFalse(snap.compare(self.warm, self.cold, None, None)["partition_match"])

    def test_tampering(self):
        for key, bad in (("source", "inplace"), ("lcp", 612), ("ds_end", 575), ("ds_start", -1)):
            with self.assertRaises(snap.Failure):
                row = copy.deepcopy(self.warm)
                row["cache"][key] = bad
                snap.certify(row, self.parts, self.args, self.seed, 612)
        for parts in ([], self.parts*2, [dict(self.parts[0], rows=1)], [dict(self.parts[0], cut=576)]):
            with self.assertRaises(snap.Failure):
                snap.certify(self.warm, parts, self.args, self.seed, 612)
        with self.assertRaises(snap.Failure):
            snap.certify(self.warm, self.parts, self.args, self.seed, 575)

    def test_matched_blocks_arent_a_snapshot(self):
        seed, parts = result(11367)
        snap.certify(seed, parts, self.args)
        warm, parts = result(11367, 128, 2, lcp=8960)
        snap.certify(warm, parts, self.args, seed, 8982)
        self.assertEqual(warm["effective_rows"], seed["effective_rows"])
        fake, parts = result(11367, 8960, 2)
        with self.assertRaises(snap.Failure):
            snap.certify(fake, parts, self.args, seed, 8982)

    def test_startup_attestation(self):
        state = dict(backend="metal", runtime_profile=dict(available=True, ssd_cache_enabled=False,
                     prefix_snapshots=16, kv_total_mib=2048), kv_cache=dict(blocks_total=2048),
                     requests=dict(total=1, active=0, pending=0, error=0, cancelled=0))
        observer = snap.SnapshotProbe("window", self.args)
        env = dict(WARPGRID_MG_INPLACE_REUSE="tiled")
        observer.configure(env)
        self.assertNotIn("WARPGRID_MG_INPLACE_REUSE", env)
        self.assertEqual(env["WARPGRID_MG_PREFIX_SNAPS"], "auto")
        with self.assertRaises(snap.Failure):
            observer.verify(state, 1)
        list(observer.capture([b"[mg-snapshot] rows=window swa=2048/10240 df2=2048/10240 per_boundary_bytes=123731968"]))
        self.assertEqual(observer.verify(state, 1)["slots"], 16)
        state["runtime_profile"]["prefix_snapshots"] = 0
        with self.assertRaises(snap.Failure):
            observer.verify(state, 1)

    def test_no_false_cold_or_layout_match(self):
        snap.certify(self.warm, self.parts, self.args, self.seed, 612)
        with self.assertRaises(ValueError):
            snap.compare(self.warm, self.warm, None, None)
        with self.assertRaises(ValueError):
            snap.compare(self.warm, self.cold, None, None, True)
        def measure(args, turns, layout, binary_hash):
            rows = [self.seed, self.warm] if len(turns) == 2 else [self.cold]
            out = copy.deepcopy(rows)
            if layout == "window":
                out[-1]["ids_sha256"] = "changed"
            return out, [None]*len(out), dict(slots=16)
        with patch.object(snap, "measure", measure):
            report = snap.run(self.args, [1, 2], "hash")
        self.assertFalse(report["passed"])
        self.assertTrue(report["metrics"]["window"]["ids_match"])
        self.assertFalse(report["metrics"]["window_vs_full_warm"]["ids_match"])
        self.assertNotIn("argmax", report["detail"]["window"]["warm"]["logits"])

    def test_miss_is_not_system_reuse(self):
        row, parts = result(679, 0, 2)
        snap.certify(row, parts, self.args, self.seed, 31)
        self.assertEqual(row["reuse"], "none")
        self.assertEqual(row["candidate_hit"], 0)
        seed, parts = result(199)
        snap.certify(seed, parts, self.args)
        warm, parts = result(161, 128, 2)
        snap.certify(warm, parts, self.args, seed, 158)
        self.assertEqual(warm["reuse"], "system_only")
        self.assertEqual(warm["aligned_stock_hit"], 0)
        self.assertEqual(warm["effective_rows"], [128, 33])

    def test_alignment_rejects_equal_end_with_different_history(self):
        self.args.snapshot_reuse = "aligned"
        with self.assertRaises(snap.Failure):
            snap.certify(self.warm, self.parts, self.args, self.seed, 612)
        out, parts = result(615, 0, 2, lcp=576)
        with self.assertRaises(snap.Failure):
            snap.certify(out, parts, self.args, self.seed, 612)
        out["cache"]["reason"] = "partition"
        snap.certify(out, parts, self.args, self.seed, 612)
        self.assertEqual(out["candidate_hit"], 576)
        self.assertEqual(out["reuse"], "none")
        self.assertEqual(out["effective_rows"], self.cold["effective_rows"])

    def test_alignment_falls_back_to_compatible_ancestor(self):
        self.args.snapshot_reuse = "aligned"
        seed, parts = result(1223)
        snap.certify(seed, parts, self.args)
        out, parts = result(891, 128, 2, lcp=832)
        snap.certify(out, parts, self.args, seed, 888)
        self.assertEqual(out["reuse"], "system_only")
        self.assertEqual(out["candidate_hit"], 704)
        self.assertEqual(out["aligned_stock_hit"], 128)
        self.assertEqual(out["effective_rows"], [128, 192, 448, 64, 59])

    def test_aligned_extra_boundaries_are_natural_only(self):
        self.args.snapshot_reuse, self.args.chunks = "aligned", "observed"
        cuts = [128, 2176, 4224, 6272, 8320, 10816, 11264, 11328]
        seed, parts = result(11367, cuts=cuts)
        snap.certify(seed, parts, self.args)
        warm, parts = result(11303, 8320, 2, lcp=11264)
        snap.certify(warm, parts, self.args, seed, 11300)
        self.assertEqual(warm["aligned_stock_hit"], 8320)
        self.assertEqual(warm["candidate_hit"], 11264)
        self.assertEqual(warm["reuse"], "content")
        seed, parts = result(11367, cuts=[128, 8960, 10816, 11264, 11328])
        with self.assertRaisesRegex(snap.Failure, "alignment changed"):
            snap.certify(seed, parts, self.args)
