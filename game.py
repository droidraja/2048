from __future__ import annotations

import numpy as np
import torch

MAX_TILE_POWER = 15
GAME_OVER_PENALTY = 1.0
INVALID_MOVE_PENALTY = 1.0
PREFERRED_CORNER = (0, 0)
MONOTONICITY_REWARD_SCALE = 0.02
EMPTY_CELL_REWARD_SCALE = 0.02
CORNER_GRADIENT_REWARD_SCALE = 0.03
CORNER_MAX_TILE_REWARD_SCALE = 0.12
SCORE_GAIN_REWARD_SCALE = 1.0 / 128.0

CORNER_GRADIENT_WEIGHTS = np.array(
    [
        [16.0, 8.0, 4.0, 2.0],
        [8.0, 4.0, 2.0, 1.0],
        [4.0, 2.0, 1.0, 0.5],
        [2.0, 1.0, 0.5, 0.25],
    ],
    dtype=np.float32,
)


def board_to_one_hot(board):
    one_hot = np.zeros((16, 4, 4), dtype=np.float32)
    for r in range(4):
        for c in range(4):
            val = int(board[r, c])
            if val > 0:
                one_hot[int(np.log2(val)), r, c] = 1.0
            else:
                one_hot[0, r, c] = 1.0
    return torch.from_numpy(one_hot)


def get_legal_actions(game):
    legal = []
    for action in range(4):
        if game.is_move_possible(action):
            legal.append(action)
    return legal


def _tile_to_power(value):
    if value <= 0:
        return 0
    return int(value).bit_length() - 1


def _encode_row(row):
    code = 0
    for idx, value in enumerate(row):
        code |= _tile_to_power(int(value)) << (idx * 4)
    return code


def _decode_code_to_row(code):
    row = np.zeros(4, dtype=np.int32)
    for idx in range(4):
        power = (code >> (idx * 4)) & 0xF
        row[idx] = 0 if power == 0 else 1 << power
    return row


def _merge_row_powers(powers):
    compact = [value for value in powers if value != 0]
    merged = []
    score_gain = 0
    idx = 0
    while idx < len(compact):
        if idx + 1 < len(compact) and compact[idx] == compact[idx + 1]:
            new_power = compact[idx] + 1
            merged.append(new_power)
            score_gain += 1 << new_power
            idx += 2
        else:
            merged.append(compact[idx])
            idx += 1
    merged.extend([0] * (4 - len(merged)))
    return merged, score_gain


def _build_lookup_tables():
    rows = np.zeros((1 << 16, 4), dtype=np.int32)
    scores = np.zeros(1 << 16, dtype=np.int32)
    changed = np.zeros(1 << 16, dtype=bool)

    for code in range(1 << 16):
        powers = [(code >> (idx * 4)) & 0xF for idx in range(4)]
        merged, score_gain = _merge_row_powers(powers)
        out_code = 0
        for idx, power in enumerate(merged):
            out_code |= power << (idx * 4)
        rows[code] = _decode_code_to_row(out_code)
        scores[code] = score_gain
        changed[code] = out_code != code

    return rows, scores, changed


LOOKUP_LEFT_ROWS, LOOKUP_LEFT_SCORES, LOOKUP_LEFT_CHANGED = _build_lookup_tables()


def _line_can_move_left(line):
    previous = 0
    seen_zero = False
    for value in line:
        if value == 0:
            seen_zero = True
            continue
        if seen_zero or value == previous:
            return True
        previous = value
    return False


class Game2048:
    def __init__(self):
        self.board = np.zeros((4, 4), dtype=np.int32)
        self.score = 0
        self.reset()

    def reset(self):
        self.board.fill(0)
        self.score = 0
        self.add_random_tile()
        self.add_random_tile()
        return self.get_state()

    def get_state(self):
        return self.board.copy()

    def _log_board(self, board):
        log_board = np.zeros_like(board, dtype=np.float32)
        non_zero = board > 0
        log_board[non_zero] = np.log2(board[non_zero]).astype(np.float32)
        return log_board

    def compute_monotonicity(self, board):
        log_board = self._log_board(board)
        row_diffs = log_board[:, :-1] - log_board[:, 1:]
        col_diffs = log_board[:-1, :] - log_board[1:, :]
        row_reward = np.maximum(row_diffs, 0.0).sum()
        col_reward = np.maximum(col_diffs, 0.0).sum()
        row_penalty = np.maximum(-row_diffs, 0.0).sum()
        col_penalty = np.maximum(-col_diffs, 0.0).sum()
        return float(row_reward + col_reward - 2.0 * (row_penalty + col_penalty))

    def compute_corner_gradient(self, board):
        return float(np.sum(self._log_board(board) * CORNER_GRADIENT_WEIGHTS))

    def compute_corner_max_tile_bonus(self, board):
        max_tile = int(np.max(board))
        if max_tile <= 0:
            return 0.0

        corner_row, corner_col = PREFERRED_CORNER
        corner_value = int(board[corner_row, corner_col])
        if corner_value != max_tile:
            return 0.0
        return float(np.log2(max_tile))

    def step(self, action):
        old_score = self.score
        old_board = self.get_state()
        old_mono = self.compute_monotonicity(old_board)
        old_empty_cells = np.sum(old_board == 0)
        old_corner_gradient = self.compute_corner_gradient(old_board)
        old_corner_bonus = self.compute_corner_max_tile_bonus(old_board)

        changed = self.apply_action(action)
        if not changed:
            reward = -INVALID_MOVE_PENALTY
            done = self.is_game_over()
            return self.get_state(), reward, done

        self.add_random_tile()

        score_gain = self.score - old_score
        if score_gain > 0:
            reward = score_gain * SCORE_GAIN_REWARD_SCALE
        else:
            reward = 0.0

        new_mono = self.compute_monotonicity(self.board)
        reward += ((new_mono - old_mono) / MAX_TILE_POWER) * MONOTONICITY_REWARD_SCALE

        new_empty_cells = np.sum(self.board == 0)
        reward += (new_empty_cells - old_empty_cells) * EMPTY_CELL_REWARD_SCALE

        new_corner_gradient = self.compute_corner_gradient(self.board)
        reward += (
            (new_corner_gradient - old_corner_gradient) / np.sum(CORNER_GRADIENT_WEIGHTS)
        ) * CORNER_GRADIENT_REWARD_SCALE

        new_corner_bonus = self.compute_corner_max_tile_bonus(self.board)
        reward += ((new_corner_bonus - old_corner_bonus) / MAX_TILE_POWER) * CORNER_MAX_TILE_REWARD_SCALE

        done = self.is_game_over()
        if done:
            reward -= GAME_OVER_PENALTY
        return self.get_state(), reward, done

    def apply_action(self, action):
        if action == 0:
            return self._move_vertical(reverse=False)
        if action == 1:
            return self._move_vertical(reverse=True)
        if action == 2:
            return self._move_horizontal(reverse=False)
        if action == 3:
            return self._move_horizontal(reverse=True)
        raise ValueError(f"Unsupported action: {action}")

    def _move_horizontal(self, reverse):
        changed = False
        for row_idx in range(4):
            row = self.board[row_idx, ::-1] if reverse else self.board[row_idx]
            code = _encode_row(row)
            new_row = LOOKUP_LEFT_ROWS[code]
            self.score += int(LOOKUP_LEFT_SCORES[code])
            changed = changed or bool(LOOKUP_LEFT_CHANGED[code])
            if reverse:
                self.board[row_idx] = new_row[::-1]
            else:
                self.board[row_idx] = new_row
        return changed

    def _move_vertical(self, reverse):
        changed = False
        for col_idx in range(4):
            col = self.board[::-1, col_idx] if reverse else self.board[:, col_idx]
            code = _encode_row(col)
            new_col = LOOKUP_LEFT_ROWS[code]
            self.score += int(LOOKUP_LEFT_SCORES[code])
            changed = changed or bool(LOOKUP_LEFT_CHANGED[code])
            if reverse:
                self.board[:, col_idx] = new_col[::-1]
            else:
                self.board[:, col_idx] = new_col
        return changed

    def add_random_tile(self):
        empty_cells = np.argwhere(self.board == 0)
        if len(empty_cells) == 0:
            return
        row, col = empty_cells[np.random.randint(len(empty_cells))]
        self.board[row, col] = 2 if np.random.random() < 0.9 else 4

    def is_game_over(self):
        if np.any(self.board == 0):
            return False
        for row in range(4):
            for col in range(3):
                if self.board[row, col] == self.board[row, col + 1]:
                    return False
        for col in range(4):
            for row in range(3):
                if self.board[row, col] == self.board[row + 1, col]:
                    return False
        return True

    def is_move_possible(self, action):
        if action == 0:
            return any(_line_can_move_left(self.board[:, col]) for col in range(4))
        if action == 1:
            return any(_line_can_move_left(self.board[::-1, col]) for col in range(4))
        if action == 2:
            return any(_line_can_move_left(self.board[row]) for row in range(4))
        if action == 3:
            return any(_line_can_move_left(self.board[row, ::-1]) for row in range(4))
        raise ValueError(f"Unsupported action: {action}")

    def display_board(self):
        for row in self.board:
            print(row)
        print(f"Score: {self.score}")
