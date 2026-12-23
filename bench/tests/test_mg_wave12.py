import unittest

from tools.mg_wave11 import digest, source_at, validate_at
from tools.mg_wave12 import cases, revisions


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

    def test_cumulative_edits_change_one_line_and_reset(self):
        plan = list(revisions(390, 3, cumulative=True))
        self.assertEqual(plan[0][3], plan[1][3])
        self.assertEqual(plan[0][3], plan[-1][3])
        for prev, curr in zip(plan[1:-2], plan[2:-1]):
            old = prev[3].splitlines()[1:-1]
            new = curr[3].splitlines()[1:-1]
            self.assertEqual(len(new), 390)
            self.assertEqual([i for i in range(390) if old[i] != new[i]], [curr[1]])
        last = plan[-2][3].splitlines()[1:-1]
        for index in (58, 214, 319):
            self.assertEqual(last[index], f"static const int item_{index:04d} = {index * 17 + 3};")
        for _, target, edit, prompt in revisions(390, 3):
            self.assertEqual(prompt, source_at(390, target, edit))

    def test_retry_after_return(self):
        for cumulative in (False, True):
            plan = list(revisions(250, 2, cumulative, retry_first=True))
            self.assertEqual(len(plan), 12)
            self.assertEqual(plan[-4][0], "return")
            for retry, original in zip(plan[-3:], plan[2:5]):
                self.assertEqual(retry[0], "retry_" + original[0])
                self.assertEqual(retry[1:], original[1:])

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
