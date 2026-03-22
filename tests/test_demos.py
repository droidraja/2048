import tempfile
import unittest
from pathlib import Path

import numpy as np

from demos import build_demo_transition, load_demo_file, load_demo_transitions, save_demo_episode


class DemoIOTests(unittest.TestCase):
    def test_save_and_load_demo_episode(self):
        transition = build_demo_transition(
            state=np.zeros((4, 4), dtype=np.int32),
            action=2,
            reward=1.5,
            next_state=np.full((4, 4), 2, dtype=np.int32),
            done=False,
            next_legal_mask=np.array([True, False, True, False], dtype=bool),
            score_gain=4,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "demo.pkl"
            save_demo_episode(path, [transition], {"player": "test"})

            transitions, metadata = load_demo_file(path)
            merged_transitions = load_demo_transitions([path])

        self.assertEqual(metadata["player"], "test")
        self.assertEqual(len(transitions), 1)
        self.assertEqual(len(merged_transitions), 1)
        self.assertEqual(transitions[0].action, 2)
        self.assertAlmostEqual(transitions[0].reward, 1.5)
        np.testing.assert_array_equal(
            transitions[0].next_legal_mask,
            np.array([True, False, True, False], dtype=bool),
        )


if __name__ == "__main__":
    unittest.main()
