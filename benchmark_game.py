import random
import statistics
import time

import numpy as np

from game import Game2048, get_legal_actions

ITERATIONS = 10
ROLLOUT_EPISODES = 200
LEGAL_ACTION_BOARDS = 10000


def set_state(game, board):
    game.board[:, :] = board
    game.score = 0


def collect_boards(num_boards, seed):
    np.random.seed(seed)
    random.seed(seed)
    boards = []
    game = Game2048()

    while len(boards) < num_boards:
        done = False
        game.reset()
        while not done and len(boards) < num_boards:
            boards.append(game.get_state())
            legal_actions = get_legal_actions(game)
            action = random.choice(legal_actions) if legal_actions else 0
            _, _, done = game.step(action)

    return boards


def benchmark_rollouts(seed, episodes):
    np.random.seed(seed)
    random.seed(seed)

    start = time.perf_counter()
    total_steps = 0
    total_score = 0

    for _ in range(episodes):
        game = Game2048()
        done = False
        while not done:
            legal_actions = get_legal_actions(game)
            action = random.choice(legal_actions) if legal_actions else 0
            _, _, done = game.step(action)
            total_steps += 1
        total_score += game.score

    elapsed = time.perf_counter() - start
    return {
        "elapsed_s": elapsed,
        "steps": total_steps,
        "steps_per_s": total_steps / elapsed,
        "mean_score": total_score / episodes,
    }


def benchmark_legal_actions(boards):
    game = Game2048()
    start = time.perf_counter()
    total_legal_actions = 0

    for board in boards:
        set_state(game, board)
        total_legal_actions += len(get_legal_actions(game))

    elapsed = time.perf_counter() - start
    return {
        "elapsed_s": elapsed,
        "boards_per_s": len(boards) / elapsed,
        "mean_legal_actions": total_legal_actions / len(boards),
    }


def main():
    boards = collect_boards(LEGAL_ACTION_BOARDS, seed=1234)
    rollout_results = []
    legal_results = []

    for iteration in range(ITERATIONS):
        seed = 1000 + iteration
        rollout_results.append(benchmark_rollouts(seed, ROLLOUT_EPISODES))
        legal_results.append(benchmark_legal_actions(boards))

    rollout_sps = [result["steps_per_s"] for result in rollout_results]
    rollout_time = [result["elapsed_s"] for result in rollout_results]
    legal_bps = [result["boards_per_s"] for result in legal_results]

    print("Game2048 benchmark")
    print(
        "  rollout: "
        f"{statistics.mean(rollout_sps):.1f} steps/s "
        f"(std {statistics.stdev(rollout_sps):.1f}), "
        f"{statistics.mean(rollout_time):.3f}s/run"
    )
    print(
        "  legal_actions: "
        f"{statistics.mean(legal_bps):.1f} boards/s "
        f"(std {statistics.stdev(legal_bps):.1f})"
    )


if __name__ == "__main__":
    main()
