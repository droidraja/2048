import random
import unittest

import numpy as np

from train import PrioritizedReplayBuffer, SumTree, get_per_beta


def make_transition(value):
    board = np.full((4, 4), value, dtype=np.int32)
    next_legal_mask = np.array([True, True, False, False], dtype=bool)
    return board, 0, float(value), board, False, next_legal_mask


class ReplayTests(unittest.TestCase):
    def test_sum_tree_updates_and_total(self):
        tree = SumTree(4)
        tree.update(0, 1.0)
        tree.update(1, 2.0)
        tree.update(2, 3.0)

        self.assertAlmostEqual(tree.total, 6.0)
        data_idx, priority = tree.get(2.5)
        self.assertEqual(data_idx, 1)
        self.assertAlmostEqual(priority, 2.0)

    def test_prioritized_replay_samples_high_priority_more_often(self):
        random.seed(0)
        np.random.seed(0)

        buffer = PrioritizedReplayBuffer(capacity=8, alpha=1.0, epsilon=1e-5)
        for idx in range(4):
            buffer.push(*make_transition(idx + 1))

        buffer.update_priorities(
            np.array([0, 1, 2, 3]),
            np.array([1.0, 1.0, 1.0, 100.0], dtype=np.float32),
        )

        counts = np.zeros(4, dtype=np.int32)
        for _ in range(200):
            sample = buffer.sample(batch_size=1, beta=0.4)
            counts[sample.indices[0]] += 1

        self.assertGreater(counts[3], counts[0])
        self.assertGreater(counts[3], counts[1])
        self.assertGreater(counts[3], counts[2])

    def test_beta_anneals_to_one(self):
        self.assertAlmostEqual(get_per_beta(0, 0.4, 1000), 0.4)
        self.assertAlmostEqual(get_per_beta(500, 0.4, 1000), 0.7)
        self.assertAlmostEqual(get_per_beta(1000, 0.4, 1000), 1.0)
        self.assertAlmostEqual(get_per_beta(2000, 0.4, 1000), 1.0)


if __name__ == "__main__":
    unittest.main()
