"""CPU-only conversation, retention and replay checks."""
from contextlib import redirect_stderr
from dataclasses import replace
import io
from types import SimpleNamespace
import unittest

from tools import mg_wave17_session as session
from tools import mg_wave17_cache as cache


def encode(body):
    # Stable per-word IDs, including one token per padding word.
    result = [1] * 140
    for m in body["messages"]:
        result.append(2 if m["role"] == "user" else 3)
        result.extend(int.from_bytes(w.encode(), "big") for w in m["content"].split())
        result.append(4)
    return tuple(result + [3])


class Session(unittest.TestCase):
    def test_limits(self):
        base = ["--model", "m", "--out", "o"]
        defaults = session.long.options(base, session=True)
        self.assertEqual((defaults.length, defaults.inplace_reuse), (16384, "exact+tiled"))
        for extra in (["--length", "8192"], ["--length", "20000"], ["--edited-first"],
                      ["--append-tiles", "--inplace-reuse", "exact"],
                      ["--length", "147456", "--max-seq-len", "150000"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                session.long.options(base + extra, session=True)

    def test_growth_branch_and_visible_history(self):
        args = SimpleNamespace(seed=1760, length=32768, tokens=128)
        seen = []

        def visit(phase, step, turn, expected):
            messages = turn.body["messages"]
            self.assertEqual(len(messages), 2*step-1)
            self.assertFalse(any("reasoning_content" in m for m in messages))
            if phase == "append":
                self.assertEqual(messages[-2], dict(role="assistant", content=f"answer {len(seen)}"))
                self.assertEqual(messages[:-2], seen[-1][0].body["messages"])
            if phase in ("edit", "rewind", "repeat"):
                old, values = seen[-1]
                self.assertEqual(len(old.ids), len(turn.ids))
                if phase == "repeat":
                    self.assertEqual((old, values), (turn, expected))
                else:
                    self.assertNotEqual(values, expected)
                    index = -7 if phase == "rewind" else -1
                    self.assertIn(values[-1], old.body["messages"][index]["content"])
                    self.assertNotIn(values[-1], messages[index]["content"])
                    self.assertIn(expected[-1], messages[index]["content"])
                    self.assertEqual(sum(x != y for x, y in zip(old.ids, turn.ids)), 1)
            seen.append((turn, expected))
            return f"answer {len(seen)}"

        turn, expected, places = session.walk(args, encode, visit)
        self.assertEqual((len(seen), len(turn.ids), len(expected)), (22, 32768, 3))
        self.assertLess(places[0], 512)
        self.assertLess(abs(places[1]-16384), 512)
        self.assertGreater(places[2], 32768-256)
        with self.assertRaisesRegex(ValueError, "leaked"):
            session.positions(encode, turn, [expected[0], expected[1], "9999999"])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            session.replace(encode, turn, -2, "south_key", expected[-1], "x")

    def test_empty_reply_does_not_create_a_synthetic_history(self):
        args = SimpleNamespace(seed=1760, length=16384, tokens=128)
        with self.assertRaisesRegex(ValueError, "missing visible"):
            session.walk(args, encode, lambda *a: " ")

    def test_generated_prefix_is_never_certified_as_reusable(self):
        geo = cache.Geometry(2048, 10240, 2048, 10240, 2048, tiled=True, exact=True)
        old = cache.Turn({}, tuple(range(4096)))
        new = cache.Turn({}, tuple(range(5000)))
        previous = old, dict(cached=0, generated=6, spec_steps=2)
        row = dict(slot=0, cached=2048, cache=dict(slot=0, lcp=4098, hit=2048, source="inplace",
                   reason="ok", hwm=4105, committed=4101, ds_start=0, ds_end=4101))
        with self.assertRaisesRegex(ValueError, "continuation"):
            cache.verify(row, new, previous, geo)
        cache.verify(row, new, previous, geo, allow_reply_prefix=True)
        self.assertEqual((row["lcp"], row["candidate"]), (4096, 4096))
        for lcp in (4095, 4102):
            with self.assertRaisesRegex(ValueError, "diagnostic"):
                cache.verify(dict(row, cache=dict(row["cache"], lcp=lcp)), new, previous,
                             geo, allow_reply_prefix=True)
        for bad, mode in ((dict(row, cached=4096), geo), (dict(cached=0), geo),
                          (row, replace(geo, aligned_chunk=0))):
            with self.assertRaisesRegex(ValueError, "continuation"):
                cache.verify(bad, new, previous, mode, allow_reply_prefix=True)
        enabled = replace(geo, append_tiles=True)
        promoted = dict(row, cached=4096, cache=dict(row["cache"], hit=4096))
        cache.verify(promoted, new, previous, enabled, allow_reply_prefix=True)
        self.assertEqual(promoted["lcp"], 4096)
        for invalid in (4097, 3840, 128):
            with self.assertRaises(ValueError):
                cache.verify(dict(promoted, cached=invalid, cache=dict(row["cache"], hit=invalid)),
                             new, previous, enabled, allow_reply_prefix=True)
        with self.assertRaisesRegex(ValueError, "DF2"):
            cache.verify(dict(promoted, cache=dict(promoted["cache"], ds_start=2049)),
                         new, previous, enabled, allow_reply_prefix=True)

    def test_append_boundaries(self):
        geo = cache.Geometry(2048, 10240, 2048, 10240, 2048, tiled=True, exact=True,
                             short_tiles=True, append_tiles=True)
        for old, new, wanted in ((1536, 2048, 0), (2048, 2049, 2048), (2560, 4097, 2560),
                                 (3072, 3840, 3072), (2658, 2939, 2432), (3968, 4080, 3584),
                                 (3968, 4096, 3968), (4096, 4097, 4096), (12288, 15360, 12288),
                                 (12544, 13952, 12288), (13952, 16384, 13952)):
            self.assertEqual(geo.append_hit(old, new), wanted)
            self.assertEqual(replace(geo, append_tiles=False).append_hit(old, new),
                             (old-1)//2048 * 2048)
        self.assertEqual(replace(geo, short_tiles=False).append_hit(3968, 4096), 3584)
        for bad in (replace(geo, window=1024), replace(geo, aligned_chunk=512),
                    replace(geo, tiled=False), replace(geo, df2_window=512)):
            with self.assertRaisesRegex(ValueError, "route"):
                bad.append_hit(3968, 4096)
        for old, new in ((0, 2048), (2048, 2048), (2048, 1800)):
            with self.assertRaises(ValueError):
                geo.append_hit(old, new)

    def test_short_partial_append(self):
        geo = cache.Geometry(2048, 10240, 2048, 10240, 2048, tiled=True, exact=True,
                             short_tiles=True, append_tiles=True, partial_tiles=True)
        self.assertEqual(geo.append_hit(3072, 3224), 3072)
        self.assertEqual(geo.append_hit(3072, 3073), 2944)
        self.assertEqual(geo.append_hit(3072, 3200), 3072)
        self.assertEqual(geo.append_hit(2560, 2561), 2432)
        self.assertEqual(geo.append_hit(1024, 1176), 0)
        self.assertEqual(session.long.expected_edit_hit(1176, 1175, geo), 0)
        self.assertEqual(geo.append_hit(2559, 2800), 2048)
        self.assertEqual(replace(geo, partial_tiles=False).append_hit(3072, 3224), 2816)
        self.assertEqual(replace(geo, short_tiles=False).append_hit(3072, 3224), 2816)
        for n in range(513, 2048):
            hit = session.long.expected_edit_hit(2048+n, 2048+n-1, geo)
            cache.verify_tile(geo, 1, 2048+n, 2048+n, 2048+n-1, hit)
            self.assertTrue(17 <= 2048+n-hit <= 144)
        for n in range(1, 129):
            self.assertEqual(geo.append_hit(3072, 3072+n), 2944 if n <= 16 else 3072)
        self.assertEqual(geo.append_hit(3968, 4096), 3968)
