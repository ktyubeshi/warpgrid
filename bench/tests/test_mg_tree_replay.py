import itertools
import math
import random
import unittest

from tools.mg_tree_replay import Node, chain, tree, validate, walk


class TreeOracle(unittest.TestCase):
    def test_noncontiguous_commit(self):
        rows = []
        for i, (token, parent) in enumerate(zip([90, 11, 12, 21, 31, 21, 22, 31],
                                                  [-1, 0, 0, 2, 3, 1, 1, 5])):
            rows.append(Node(token, parent, 0, 0, 0))
        truth = [12, 21, 31, 99]
        self.assertEqual(walk(rows, truth, set(), 4), [0, 2, 3, 4])
        self.assertEqual(walk(rows, truth, set(), 2), [0, 2])
        self.assertEqual(walk(rows, truth, {21}, 4), [0, 2])
        with self.assertRaises(ValueError):
            walk(rows, truth[:2], set(), 4)

    def test_ties_limits_and_eos(self):
        levels = [dict(ids=[2, 1], scores=[[0, 0]] * (2 if d else 1)) for d in range(7)]
        validate(levels, 2)
        self.assertEqual(chain(levels), [2]*7)
        self.assertEqual(tree(0, [], set(), 0), [Node(0, -1, 0, 1, 0)])
        for budget in (0, 1, 7, 15, 31):
            self.assertEqual(len(tree(0, levels, set(), budget)), budget+1)
        nodes = tree(0, levels, set(), 63)
        self.assertEqual(nodes[1].token, 1)
        self.assertEqual(nodes[-1].ancestors >> 63, 1)
        for i, n in enumerate(nodes[1:], 1):
            self.assertLess(n.parent, i)
            self.assertEqual(n.ancestors, (1 << i) | nodes[n.parent].ancestors)
        leaves = tree(0, levels, {1}, 63)
        self.assertTrue(all(leaves[n.parent].token != 1 for n in leaves[1:]))
        with self.assertRaises(ValueError):
            tree(0, levels, set(), 64)
        for level in (dict(ids=[1, 1], scores=[[0, 1]]),
                      dict(ids=[1, 2], scores=[[math.nan, 1]])):
            with self.assertRaises(ValueError):
                validate([level], 2)

    def test_exhaustive_small_trees(self):
        rng = random.Random(14)
        for _ in range(1000):
            levels = [dict(ids=[0, 1], scores=[[rng.uniform(-4, 4) for _ in range(2)]
                                                for _ in range(2 if d else 1)]) for d in range(3)]
            costs = []
            for depth in range(1, 4):
                for seq in itertools.product(range(2), repeat=depth):
                    cost = 0
                    for i, token in enumerate(seq):
                        scores = levels[i]["scores"][seq[i-1] if i else 0]
                        cost += math.log(sum(map(math.exp, scores))) - scores[token]
                    costs.append((cost, seq))
            nodes = tree(3, levels, set(), 7)
            paths = [()]
            for n, (cost, seq) in zip(nodes[1:], sorted(costs)[:7]):
                paths.append(paths[n.parent]+(n.token,))
                self.assertEqual(paths[-1], seq)
                self.assertAlmostEqual(cost, n.cost)
            self.assertEqual(len(paths), 8)
