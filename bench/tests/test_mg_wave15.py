import unittest

from tools.mg_wave15_input import digest, prepare


class TestWave15(unittest.TestCase):
    def setUp(self):
        self.plain = dict(prompt_ids=[1, 2], prompt_sha256=digest([1, 2]),
                          gen_ids=[3, 4, 5, 6], output_sha256=digest([3, 4, 5, 6]))
        self.trial = dict(prompt_tokens=2, prompt_sha256=digest([1, 2]),
                          output_sha256=digest([3, 4, 5, 7]))
        self.rows = [dict(type="tree_truth", ids=[3, 4, 5, 7]),
                     dict(type="spec_round", round_idx=0, emitted=1, verify_k=2),
                     dict(type="spec_round", round_idx=1, emitted=2, verify_k=2),
                     dict(type="tree_shadow", round_idx=1, offset=2, pos=3, anchor=4, drafts=[5, 9])]

    def test_accepted_prefix(self):
        self.assertEqual(prepare(self.plain, self.trial, self.rows),
                         ((2, 3, 3, 1), [1, 2, 3, 4, 5, 9]))

    def test_divergence_on_anchor_row(self):
        self.plain.update(gen_ids=[3, 4, 8], output_sha256=digest([3, 4, 8]))
        self.assertEqual(prepare(self.plain, self.trial, self.rows)[0], (2, 3, 3, 0))

    def test_reject_corrupt_data(self):
        for bad in (dict(offset=3), dict(pos=1), dict(anchor=3), dict(drafts=[9, 9]),
                    dict(drafts=[5, -1]), dict(round_idx=0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                prepare(self.plain, self.trial, self.rows[:-1]+[dict(self.rows[-1], **bad)])
        self.rows[0]["ids"][0] += 1
        with self.assertRaises(ValueError):
            prepare(self.plain, self.trial, self.rows)
