import unittest

import numpy as np

from game import Game2048, board_to_one_hot, get_legal_actions


def set_game_state(game, board, score=0):
    game.board[:, :] = np.asarray(board, dtype=np.int32)
    game.score = score


class Game2048Tests(unittest.TestCase):
    def test_board_to_one_hot_marks_empty_and_tiles(self):
        board = np.array(
            [
                [0, 2, 4, 0],
                [8, 0, 0, 16],
                [0, 0, 0, 0],
                [32, 64, 128, 256],
            ],
            dtype=np.int32,
        )

        one_hot = board_to_one_hot(board)

        self.assertEqual(one_hot.shape, (16, 4, 4))
        self.assertEqual(one_hot[0, 0, 0].item(), 1.0)
        self.assertEqual(one_hot[1, 0, 1].item(), 1.0)
        self.assertEqual(one_hot[2, 0, 2].item(), 1.0)
        self.assertEqual(one_hot[4, 1, 3].item(), 1.0)
        self.assertEqual(one_hot[8, 3, 3].item(), 1.0)

    def test_left_move_merges_and_scores(self):
        game = Game2048()
        set_game_state(
            game,
            [
                [2, 0, 2, 4],
                [4, 4, 4, 0],
                [2, 2, 2, 2],
                [0, 0, 0, 0],
            ],
        )

        changed = game.apply_action(2)

        self.assertTrue(changed)
        np.testing.assert_array_equal(
            game.board,
            np.array(
                [
                    [4, 4, 0, 0],
                    [8, 4, 0, 0],
                    [4, 4, 0, 0],
                    [0, 0, 0, 0],
                ],
                dtype=np.int32,
            ),
        )
        self.assertEqual(game.score, 20)

    def test_legal_actions_known_boards(self):
        game = Game2048()
        set_game_state(
            game,
            [
                [2, 4, 8, 16],
                [32, 64, 128, 256],
                [2, 4, 8, 16],
                [32, 64, 128, 256],
            ],
        )
        self.assertEqual(get_legal_actions(game), [])

        set_game_state(
            game,
            [
                [2, 0, 4, 8],
                [0, 0, 16, 32],
                [2, 4, 8, 16],
                [32, 64, 128, 256],
            ],
        )
        self.assertEqual(get_legal_actions(game), [0, 1, 2, 3])

        set_game_state(
            game,
            [
                [2, 4, 8, 16],
                [2, 32, 64, 128],
                [4, 16, 32, 64],
                [8, 128, 256, 512],
            ],
        )
        self.assertEqual(get_legal_actions(game), [0, 1])

    def test_is_move_possible_does_not_mutate_board_or_score(self):
        game = Game2048()
        board = np.array(
            [
                [2, 0, 2, 4],
                [4, 4, 4, 0],
                [2, 2, 2, 2],
                [0, 0, 0, 0],
            ],
            dtype=np.int32,
        )
        set_game_state(game, board, score=99)

        self.assertTrue(game.is_move_possible(2))
        np.testing.assert_array_equal(game.board, board)
        self.assertEqual(game.score, 99)

    def test_step_with_seeded_random_tile(self):
        board = np.array(
            [
                [2, 2, 4, 8],
                [16, 32, 0, 0],
                [4, 8, 16, 0],
                [2, 0, 0, 0],
            ],
            dtype=np.int32,
        )

        game = Game2048()
        set_game_state(game, board, 100)

        np.random.seed(123)
        next_state, reward, done = game.step(2)

        self.assertFalse(done)
        self.assertGreater(reward, 0.0)
        self.assertEqual(game.score, 104)
        self.assertEqual(next_state.shape, (4, 4))

    def test_monotonicity_prefers_ordered_board(self):
        game = Game2048()
        ordered = np.array(
            [
                [128, 64, 32, 16],
                [64, 32, 16, 8],
                [32, 16, 8, 4],
                [16, 8, 4, 2],
            ],
            dtype=np.int32,
        )
        mixed = np.array(
            [
                [16, 128, 8, 64],
                [32, 4, 64, 2],
                [8, 16, 2, 32],
                [4, 2, 32, 8],
            ],
            dtype=np.int32,
        )

        self.assertGreater(
            game.compute_monotonicity(ordered),
            game.compute_monotonicity(mixed),
        )

    def test_corner_strategy_prefers_max_tile_in_preferred_corner(self):
        game = Game2048()
        anchored = np.array(
            [
                [256, 64, 32, 16],
                [64, 32, 16, 8],
                [32, 16, 8, 4],
                [16, 8, 4, 2],
            ],
            dtype=np.int32,
        )
        centered = np.array(
            [
                [64, 32, 16, 8],
                [32, 256, 8, 4],
                [16, 8, 4, 2],
                [8, 4, 2, 0],
            ],
            dtype=np.int32,
        )

        self.assertGreater(
            game.compute_corner_gradient(anchored),
            game.compute_corner_gradient(centered),
        )
        self.assertGreater(
            game.compute_corner_max_tile_bonus(anchored),
            game.compute_corner_max_tile_bonus(centered),
        )


if __name__ == "__main__":
    unittest.main()
