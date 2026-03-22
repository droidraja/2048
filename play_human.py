from __future__ import annotations

import argparse
from datetime import datetime

import numpy as np

from demos import ACTION_LABELS, KEY_TO_ACTION, build_demo_transition, ensure_demo_dir, save_demo_episode
from game import Game2048, get_legal_actions


def render_board(game):
    board = game.board
    print("\nScore:", game.score)
    print("+------+------+------+------+")
    for row in board:
        cells = [f"{value:4d}" if value else "   ." for value in row]
        print("| " + " | ".join(cells) + " |")
        print("+------+------+------+------+")


def prompt_action():
    while True:
        choice = input("Move [w/a/s/d], restart [r], quit [q]: ").strip().lower()
        if choice in {"w", "a", "s", "d", "r", "q"}:
            return choice
        print("Unsupported input.")


def record_episode(output_dir, player_name):
    game = Game2048()
    transitions = []

    while True:
        render_board(game)
        legal_actions = get_legal_actions(game)
        print("Legal:", ", ".join(ACTION_LABELS[action] for action in legal_actions) or "none")

        choice = prompt_action()
        if choice == "q":
            return False
        if choice == "r":
            break

        action = KEY_TO_ACTION[choice]
        if action not in legal_actions:
            print("Illegal move.")
            continue

        state = game.get_state()
        old_score = game.score
        next_state, reward, done = game.step(action)
        next_legal_mask = np.zeros(4, dtype=bool)
        if not done:
            next_legal_mask[get_legal_actions(game)] = True
        transitions.append(
            build_demo_transition(
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                done=done,
                next_legal_mask=next_legal_mask,
                score_gain=game.score - old_score,
            )
        )
        if done:
            render_board(game)
            print("Game over.")
            break

    if transitions:
        output_dir = ensure_demo_dir(output_dir)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_dir / f"demo_{timestamp}.pkl"
        save_demo_episode(
            output_path,
            transitions,
            metadata={
                "player": player_name,
                "final_score": int(game.score),
                "max_tile": int(np.max(game.board)),
                "num_steps": len(transitions),
            },
        )
        print(f"Saved demo: {output_path}")
    else:
        print("No transitions recorded.")
    return True


def main():
    parser = argparse.ArgumentParser(description="Play 2048 in the terminal and record demonstrations.")
    parser.add_argument("--output-dir", default="demos", help="Directory to store recorded episodes")
    parser.add_argument("--player-name", default="human", help="Metadata label for the demo recorder")
    args = parser.parse_args()

    while True:
        keep_going = record_episode(args.output_dir, args.player_name)
        if not keep_going:
            break
        again = input("Record another episode? [Y/n]: ").strip().lower()
        if again not in {"", "y", "yes"}:
            break


if __name__ == "__main__":
    main()
