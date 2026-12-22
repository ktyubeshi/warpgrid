import unittest

from tools.mg_wave11 import digest, source_at, validate_at
from tools.mg_wave12 import cases


class TestMixedEdits(unittest.TestCase):
    def test_positions_and_return(self):
        plan = list(cases(390, 3))
        self.assertEqual(len(plan), 12)
        self.assertEqual(plan[0][1:], plan[1][1:])
        self.assertEqual(plan[0][1:], plan[-1][1:])
        self.assertEqual([target for _, target, _ in plan[2:5]], [58, 214, 319])
        for name, target, edit in plan[2:-1]:
            with self.subTest(case=name):
                old = source_at(390, target, 0).splitlines()
                new = source_at(390, target, edit).splitlines()
                self.assertEqual([i for i, pair in enumerate(zip(old, new)) if pair[0] != pair[1]],
                                 [target + 1])
                self.assertIn(f"= {target * 17 + edit};", new[target + 1])

    def test_reference_and_stale_cache(self):
        row = dict(case="early_2", target=58, edit=2, tokens=4782, cached=832, generated=45,
                   stop="stop", prompt_sha="test", output_sha=digest("988"))
        validate_at(row, 58, 2, dict(row, cached=128))
        for change in (dict(case="cold"), dict(cached=4782), dict(cached=100),
                       dict(output_sha=digest("987")), dict(stop="length")):
            with self.assertRaises(ValueError):
                validate_at(dict(row, **change), 58, 2)
        with self.assertRaises(ValueError):
            validate_at(row, 58, 2, dict(row, generated=46))
