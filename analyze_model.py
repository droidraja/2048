import argparse
import random

import numpy as np
import torch

from game import Game2048, get_legal_actions
from train import BatchBuffers, CNN, evaluate_policy, set_seed


def infer_dueling(state_dict):
    return "value_head.weight" in state_dict and "advantage_head.weight" in state_dict


def load_model(checkpoint_path, device):
    state_dict = torch.load(checkpoint_path, map_location=device)
    model = CNN(dueling=infer_dueling(state_dict)).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, state_dict


def summarize_weights(state_dict, near_zero_threshold):
    rows = []
    for name, tensor in state_dict.items():
        flat = tensor.detach().float().reshape(-1)
        entry = {
            "name": name,
            "shape": tuple(tensor.shape),
            "mean": flat.mean().item(),
            "std": flat.std(unbiased=False).item(),
            "min": flat.min().item(),
            "max": flat.max().item(),
            "near_zero_frac": (flat.abs() <= near_zero_threshold).float().mean().item(),
        }
        if tensor.ndim > 1:
            row_view = tensor.detach().float().reshape(tensor.shape[0], -1)
            row_norms = row_view.norm(dim=1)
            entry.update(
                {
                    "row_norm_min": row_norms.min().item(),
                    "row_norm_mean": row_norms.mean().item(),
                    "row_norm_max": row_norms.max().item(),
                    "dead_rows": int((row_norms <= near_zero_threshold).sum().item()),
                }
            )
        rows.append(entry)
    return rows


def sample_random_states(num_states, seed):
    rng = random.Random(seed)
    states = []
    for _ in range(num_states):
        game = Game2048()
        rollout_steps = rng.randint(0, 200)
        for _ in range(rollout_steps):
            legal_actions = get_legal_actions(game)
            if not legal_actions:
                break
            _, _, done = game.step(rng.choice(legal_actions))
            if done:
                break
        states.append(game.get_state())
    return states


@torch.no_grad()
def summarize_activations(model, states, activation_threshold):
    device = next(model.parameters()).device
    batch_buffers = BatchBuffers(1, device)
    activation_store = {"conv1": [], "conv2": [], "fc1": []}
    q_values = []

    for board in states:
        x = batch_buffers.encode_action_state(board)
        conv1 = torch.relu(model.conv1(x))
        conv2 = torch.relu(model.conv2(conv1))
        flat = conv2.reshape(conv2.shape[0], -1)
        fc1 = torch.relu(model.fc1(flat))

        if model.dueling:
            value = model.value_head(fc1)
            advantage = model.advantage_head(fc1)
            q = value + advantage - advantage.mean(dim=1, keepdim=True)
        else:
            q = model.head(fc1)

        activation_store["conv1"].append(conv1.reshape(1, conv1.shape[1], -1).mean(dim=2).cpu())
        activation_store["conv2"].append(conv2.reshape(1, conv2.shape[1], -1).mean(dim=2).cpu())
        activation_store["fc1"].append(fc1.cpu())
        q_values.append(q.cpu())

    summaries = []
    for name, values in activation_store.items():
        activations = torch.cat(values, dim=0)
        active = activations > activation_threshold
        active_fraction = active.float().mean(dim=0)
        dead_units = (~active).all(dim=0)
        mostly_dead_units = (active_fraction <= 0.05)
        summaries.append(
            {
                "name": name,
                "units": int(activations.shape[1]),
                "mean_activation": activations.mean().item(),
                "mean_active_fraction": active.float().mean().item(),
                "dead_units": int(dead_units.sum().item()),
                "mostly_dead_units": int(mostly_dead_units.sum().item()),
            }
        )

    q_tensor = torch.cat(q_values, dim=0)
    q_summary = {
        "mean": q_tensor.mean().item(),
        "std": q_tensor.std(unbiased=False).item(),
        "min": q_tensor.min().item(),
        "max": q_tensor.max().item(),
    }
    return summaries, q_summary


def format_ratio(count, total):
    if total == 0:
        return "0/0 (0.0%)"
    return f"{count}/{total} ({100.0 * count / total:.1f}%)"


def print_weight_report(rows):
    print("== Weight Statistics ==")
    for row in rows:
        print(
            f"{row['name']}: shape={row['shape']}, mean={row['mean']:.4f}, std={row['std']:.4f}, "
            f"min={row['min']:.4f}, max={row['max']:.4f}, near_zero={row['near_zero_frac']:.3f}"
        )
        if "row_norm_min" in row:
            print(
                f"  row_norms min/mean/max={row['row_norm_min']:.4f}/{row['row_norm_mean']:.4f}/{row['row_norm_max']:.4f}, "
                f"dead_rows={row['dead_rows']}"
            )


def print_activation_report(summaries, q_summary):
    print("\n== Activation Statistics ==")
    for row in summaries:
        print(
            f"{row['name']}: units={row['units']}, dead={format_ratio(row['dead_units'], row['units'])}, "
            f"mostly_dead={format_ratio(row['mostly_dead_units'], row['units'])}, "
            f"mean_activation={row['mean_activation']:.4f}, mean_active_fraction={row['mean_active_fraction']:.4f}"
        )
    print(
        f"Q-values: mean={q_summary['mean']:.4f}, std={q_summary['std']:.4f}, "
        f"min={q_summary['min']:.4f}, max={q_summary['max']:.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description="Analyze a saved 2048 DQN checkpoint.")
    parser.add_argument("--checkpoint", default="policy_net.pt", help="Path to the saved .pt state_dict")
    parser.add_argument("--device", default="cpu", help="Torch device to use for analysis")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for state sampling")
    parser.add_argument("--sample-states", type=int, default=512, help="Number of game states to probe")
    parser.add_argument(
        "--activation-threshold",
        type=float,
        default=1e-8,
        help="Activation values at or below this are treated as inactive",
    )
    parser.add_argument(
        "--near-zero-threshold",
        type=float,
        default=1e-8,
        help="Weights with absolute value at or below this are treated as near zero",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=0,
        help="If > 0, run greedy policy evaluation to measure gameplay quality",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device(args.device)
    model, state_dict = load_model(args.checkpoint, device)

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Architecture: {'dueling CNN' if model.dueling else 'CNN'}")
    print(f"Device: {device}")

    weight_rows = summarize_weights(state_dict, args.near_zero_threshold)
    print_weight_report(weight_rows)

    sampled_states = sample_random_states(args.sample_states, args.seed)
    activation_rows, q_summary = summarize_activations(
        model, sampled_states, args.activation_threshold
    )
    print_activation_report(activation_rows, q_summary)

    if args.eval_episodes > 0:
        eval_buffers = BatchBuffers(1, device)
        metrics = evaluate_policy(model, eval_buffers, args.eval_episodes)
        print("\n== Policy Evaluation ==")
        for key, value in metrics.items():
            print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
