import os
import random
import sys
import time
import tracemalloc
import argparse
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import wandb

from demos import load_demo_transitions
from game import Game2048, get_legal_actions


class CNN(nn.Module):
    def __init__(self, dueling=False):
        super(CNN, self).__init__()
        self.dueling = dueling
        self.activation = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        # Keep 4x4 spatial structure intact so the network can model global board ordering.
        self.conv1 = nn.Conv2d(16, 64, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.res_conv1 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.res_conv2 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        if self.dueling:
            self.value_head = nn.Linear(256, 1)
            self.advantage_head = nn.Linear(256, 4)
        else:
            # Output: 4 neurons (Up, Down, Left, Right)
            self.head = nn.Linear(256, 4)
        self._init_weights()

    def _init_weights(self):
        for module in (self.conv1, self.conv2, self.res_conv1, self.res_conv2, self.fc1):
            init.kaiming_normal_(module.weight, nonlinearity="leaky_relu", a=0.01)
            init.zeros_(module.bias)

        # Keep initial Q values close to zero while avoiding perfectly tied heads.
        if self.dueling:
            init.normal_(self.value_head.weight, mean=0.0, std=1e-4)
            init.zeros_(self.value_head.bias)
            init.normal_(self.advantage_head.weight, mean=0.0, std=1e-4)
            with torch.no_grad():
                self.advantage_head.bias.copy_(
                    torch.linspace(-1.5e-4, 1.5e-4, steps=self.advantage_head.out_features)
                )
        else:
            init.normal_(self.head.weight, mean=0.0, std=1e-4)
            with torch.no_grad():
                self.head.bias.copy_(torch.linspace(-1.5e-4, 1.5e-4, steps=self.head.out_features))

    def forward(self, x):
        # x shape: (batch_size, 16, 4, 4)
        batch_size = x.shape[0]
        
        # Convolutional stem preserves board resolution before a residual refinement block.
        x = self.activation(self.conv1(x))
        x = self.activation(self.conv2(x))
        residual = x
        x = self.activation(self.res_conv1(x))
        x = self.res_conv2(x)
        x = self.activation(x + residual)
        
        # Flatten for fully connected layers
        x = x.view(batch_size, -1)
        
        # Fully connected layers
        x = self.activation(self.fc1(x))
        if not self.dueling:
            return self.head(x)

        value = self.value_head(x)
        advantage = self.advantage_head(x)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class BackupReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)
    
    def __len__(self):
        return len(self.buffer)


class ReplayBuffer:
    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, next_legal_mask):
        self.buffer.append(
            (
                np.array(state, dtype=np.int32, copy=True),
                action,
                reward,
                np.array(next_state, dtype=np.int32, copy=True),
                done,
                np.array(next_legal_mask, dtype=bool, copy=True),
            )
        )

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)


@dataclass
class PrioritizedSample:
    transitions: list
    indices: np.ndarray
    weights: np.ndarray


class SumTree:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float32)

    @property
    def total(self):
        return float(self.tree[0])

    def update(self, data_idx, priority):
        tree_idx = data_idx + self.capacity - 1
        change = float(priority) - float(self.tree[tree_idx])
        self.tree[tree_idx] = float(priority)

        while tree_idx != 0:
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += change

    def get(self, value):
        idx = 0
        while idx < self.capacity - 1:
            left = 2 * idx + 1
            right = left + 1
            if value <= self.tree[left]:
                idx = left
            else:
                value -= self.tree[left]
                idx = right
        return idx - (self.capacity - 1), self.tree[idx]


class PrioritizedReplayBuffer:
    def __init__(self, capacity=50000, alpha=0.6, epsilon=1e-5):
        self.capacity = capacity
        self.alpha = alpha
        self.epsilon = epsilon
        self.storage = [None] * capacity
        self.tree = SumTree(capacity)
        self.position = 0
        self.size = 0
        self.max_priority = 1.0

    def push(self, state, action, reward, next_state, done, next_legal_mask):
        transition = (
            np.array(state, dtype=np.int32, copy=True),
            action,
            reward,
            np.array(next_state, dtype=np.int32, copy=True),
            done,
            np.array(next_legal_mask, dtype=bool, copy=True),
        )
        self.storage[self.position] = transition
        self.tree.update(self.position, self.max_priority)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, beta):
        if self.size < batch_size or self.tree.total <= 0.0:
            return None

        transitions = []
        indices = np.empty(batch_size, dtype=np.int64)
        weights = np.empty(batch_size, dtype=np.float32)
        segment = self.tree.total / batch_size
        leaf_priorities = self.tree.tree[self.capacity - 1 : self.capacity - 1 + self.size]
        positive_leaf_priorities = leaf_priorities[leaf_priorities > 0]
        if positive_leaf_priorities.size == 0:
            return None
        min_priority = np.min(positive_leaf_priorities)
        min_prob = max(min_priority / self.tree.total, 1e-12)
        max_weight = (self.size * min_prob) ** (-beta)

        for batch_idx in range(batch_size):
            start = segment * batch_idx
            end = segment * (batch_idx + 1)
            data_idx = -1
            priority = 0.0
            transition = None
            for _ in range(8):
                value = random.uniform(start, np.nextafter(end, start))
                data_idx, priority = self.tree.get(value)
                transition = self.storage[data_idx]
                if transition is not None and priority > 0:
                    break
            if transition is None or priority <= 0:
                valid_indices = [idx for idx in range(self.size) if self.storage[idx] is not None]
                data_idx = random.choice(valid_indices)
                priority = self.tree.tree[data_idx + self.capacity - 1]
                transition = self.storage[data_idx]
            probability = max(priority / self.tree.total, 1e-12)
            weights[batch_idx] = ((self.size * probability) ** (-beta)) / max_weight
            indices[batch_idx] = data_idx
            transitions.append(transition)

        return PrioritizedSample(transitions=transitions, indices=indices, weights=weights)

    def update_priorities(self, indices, td_errors):
        priorities = (np.abs(td_errors) + self.epsilon) ** self.alpha
        for idx, priority in zip(indices, priorities):
            self.tree.update(int(idx), float(priority))
        if len(priorities) > 0:
            self.max_priority = max(self.max_priority, float(np.max(priorities)))

    def random_transitions(self, sample_size):
        valid = self.storage[: self.size]
        return random.sample(valid, sample_size)

    def __len__(self):
        return self.size


class BatchBuffers:
    def __init__(self, batch_size, device):
        self.batch_size = batch_size
        self.device = device

        self.state_boards_np = np.zeros((batch_size, 4, 4), dtype=np.int32)
        self.next_state_boards_np = np.zeros((batch_size, 4, 4), dtype=np.int32)
        self.actions_np = np.zeros(batch_size, dtype=np.int64)
        self.rewards_np = np.zeros(batch_size, dtype=np.float32)
        self.dones_np = np.zeros(batch_size, dtype=np.float32)
        self.next_legal_masks_np = np.zeros((batch_size, 4), dtype=bool)

        self.state_boards = torch.empty((batch_size, 4, 4), dtype=torch.long, device=device)
        self.next_state_boards = torch.empty((batch_size, 4, 4), dtype=torch.long, device=device)
        self.states = torch.empty((batch_size, 16, 4, 4), dtype=torch.float32, device=device)
        self.next_states = torch.empty((batch_size, 16, 4, 4), dtype=torch.float32, device=device)
        self.actions = torch.empty(batch_size, dtype=torch.long, device=device)
        self.rewards = torch.empty(batch_size, dtype=torch.float32, device=device)
        self.dones = torch.empty(batch_size, dtype=torch.float32, device=device)
        self.next_legal_masks = torch.empty((batch_size, 4), dtype=torch.bool, device=device)
        self.importance_weights = torch.empty(batch_size, dtype=torch.float32, device=device)

        self.action_board = torch.empty((1, 4, 4), dtype=torch.long, device=device)
        self.action_state = torch.empty((1, 16, 4, 4), dtype=torch.float32, device=device)

    def _encode_boards(self, board_tensor, out_tensor):
        powers = torch.zeros_like(board_tensor)
        non_zero = board_tensor > 0
        powers[non_zero] = board_tensor[non_zero].to(torch.float32).log2().to(torch.long)
        out_tensor.zero_()
        out_tensor.scatter_(1, powers.unsqueeze(1), 1.0)

    def encode_action_state(self, board):
        self.action_board[0].copy_(torch.from_numpy(np.asarray(board, dtype=np.int32)))
        self._encode_boards(self.action_board, self.action_state)
        return self.action_state

    def load_batch(self, batch):
        for idx, (state, action, reward, next_state, done, next_legal_mask) in enumerate(batch):
            self.state_boards_np[idx] = state
            self.actions_np[idx] = action
            self.rewards_np[idx] = reward
            self.next_state_boards_np[idx] = next_state
            self.dones_np[idx] = done
            self.next_legal_masks_np[idx] = next_legal_mask

        self.state_boards.copy_(torch.from_numpy(self.state_boards_np))
        self.next_state_boards.copy_(torch.from_numpy(self.next_state_boards_np))
        self.actions.copy_(torch.from_numpy(self.actions_np))
        self.rewards.copy_(torch.from_numpy(self.rewards_np))
        self.dones.copy_(torch.from_numpy(self.dones_np))
        self.next_legal_masks.copy_(torch.from_numpy(self.next_legal_masks_np))

        self._encode_boards(self.state_boards, self.states)
        self._encode_boards(self.next_state_boards, self.next_states)

    def load_importance_weights(self, weights):
        self.importance_weights.copy_(torch.from_numpy(weights))


def select_action(state_board, epsilon, model, batch_buffers, game):
    legal_actions = get_legal_actions(game)
    if not legal_actions:  # Game truly over
        return random.randint(0, 3)

    if random.random() < epsilon:
        return random.choice(legal_actions)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            q_values = model(batch_buffers.encode_action_state(state_board))
            # Mask illegal actions by setting their Q-value to -inf.
            mask = torch.full_like(q_values, float("-inf"))
            mask[0, legal_actions] = 0
            return (q_values + mask).argmax().item()
    finally:
        if was_training:
            model.train()


def train_step(model, target_model, optimizer, replay_buffer, batch_size, gamma, beta, batch_buffers):
    if len(replay_buffer) < batch_size:
        return None

    sample = replay_buffer.sample(batch_size, beta)
    if sample is None or len(sample.transitions) < batch_size:
        return None

    batch_buffers.load_batch(sample.transitions)
    batch_buffers.load_importance_weights(sample.weights)
    states = batch_buffers.states
    actions = batch_buffers.actions
    rewards = batch_buffers.rewards
    next_states = batch_buffers.next_states
    dones = batch_buffers.dones
    next_legal_masks = batch_buffers.next_legal_masks
    importance_weights = batch_buffers.importance_weights
    
    model.train()
    # Current Q values
    current_q = model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    
    # Double DQN target with legal-action masking.
    with torch.no_grad():
        next_policy_q = model(next_states).masked_fill(~next_legal_masks, float("-inf"))
        next_actions = next_policy_q.argmax(dim=1, keepdim=True)
        next_target_q = target_model(next_states).gather(1, next_actions).squeeze(1)
        has_legal_action = next_legal_masks.any(dim=1)
        next_q = torch.where(
            has_legal_action,
            next_target_q,
            torch.zeros_like(rewards),
        )
        target_q = rewards + gamma * next_q * (1 - dones)

    td_errors = target_q - current_q
    per_sample_loss = F.smooth_l1_loss(current_q, target_q, reduction="none")
    loss = (importance_weights * per_sample_loss).mean()
    
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
    optimizer.step()

    replay_buffer.update_priorities(sample.indices, td_errors.detach().abs().cpu().numpy())

    return {
        "loss": loss.item(),
        "td_error_mean": td_errors.detach().abs().mean().item(),
        "priority_mean": float(np.mean(sample.weights)),
    }


@torch.no_grad()
def soft_update_target_network(target_model, model, tau):
    for target_param, param in zip(target_model.parameters(), model.parameters()):
        target_param.data.lerp_(param.data, tau)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_epsilon(step, eps_start, eps_end, eps_decay):
    return eps_end + (eps_start - eps_end) * np.exp(-step / eps_decay)


def get_per_beta(step, beta_start, beta_frames):
    progress = min(1.0, step / max(beta_frames, 1))
    return beta_start + (1.0 - beta_start) * progress


def build_config():
    return {
        "episodes": 50000,
        "batch_size": 256,
        "gamma": 0.99,
        "eps_start": 1.0,
        "eps_end": 0.1,
        "eps_decay": 300000,
        "target_tau": 0.005,
        "learning_rate": 5e-4,
        "train_every": 4,
        "warmup_steps": 5000,
        "replay_capacity": 200000,
        "per_alpha": 0.6,
        "per_beta_start": 0.4,
        "per_beta_frames": 300000,
        "per_epsilon": 1e-5,
        "seed": 42,
        "log_every": 50,
        "eval_every": 250,
        "eval_episodes": 20,
        "project": "2048-dqn",
        "run_name": None,
        "dueling_dqn": True,
        "memory_debug": True,
        "memory_log_every": 50,
        "demo_paths": [],
        "pretrain_epochs": 0,
        "pretrain_batch_size": 256,
        "pretrain_learning_rate": 1e-4,
        "pretrain_eval_split": 0.1,
        "pretrain_shuffle_seed": 42,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train a DQN agent for 2048.")
    parser.add_argument(
        "--demo-path",
        action="append",
        dest="demo_paths",
        default=None,
        help="Path to a recorded human demo file. Pass multiple times to use multiple files.",
    )
    parser.add_argument(
        "--demo-dir",
        default=None,
        help="Directory containing recorded human demo files.",
    )
    parser.add_argument(
        "--pretrain-epochs",
        type=int,
        default=None,
        help="Number of supervised pretraining epochs to run before DQN.",
    )
    parser.add_argument(
        "--pretrain-batch-size",
        type=int,
        default=None,
        help="Batch size for supervised pretraining.",
    )
    parser.add_argument(
        "--pretrain-learning-rate",
        type=float,
        default=None,
        help="Learning rate for supervised pretraining.",
    )
    return parser.parse_args()


def resolve_demo_paths(args):
    paths = []
    if args.demo_paths:
        paths.extend(args.demo_paths)
    if args.demo_dir:
        if not os.path.isdir(args.demo_dir):
            raise FileNotFoundError(f"Demo directory not found: {args.demo_dir}")
        for entry in sorted(os.listdir(args.demo_dir)):
            if entry.endswith(".pkl"):
                paths.append(os.path.join(args.demo_dir, entry))
    return paths


def _encode_demo_states(transitions):
    states = np.stack([transition.state for transition in transitions]).astype(np.int32)
    actions = np.array([transition.action for transition in transitions], dtype=np.int64)
    return states, actions


def _pretrain_batch_metrics(model, state_batch, action_batch):
    logits = model(state_batch)
    loss = F.cross_entropy(logits, action_batch)
    predictions = logits.argmax(dim=1)
    accuracy = (predictions == action_batch).float().mean().item()
    return loss, accuracy


def pretrain_from_demos(model, demo_transitions, device, config):
    if not demo_transitions or config["pretrain_epochs"] <= 0:
        return None

    states_np, actions_np = _encode_demo_states(demo_transitions)
    permutation = np.random.default_rng(config["pretrain_shuffle_seed"]).permutation(len(states_np))
    states_np = states_np[permutation]
    actions_np = actions_np[permutation]

    eval_count = int(len(states_np) * config["pretrain_eval_split"])
    if eval_count <= 0 and len(states_np) > 1:
        eval_count = 1
    if eval_count >= len(states_np):
        eval_count = max(0, len(states_np) - 1)

    train_states_np = states_np[eval_count:]
    train_actions_np = actions_np[eval_count:]
    eval_states_np = states_np[:eval_count]
    eval_actions_np = actions_np[:eval_count]

    if len(train_states_np) == 0:
        return None

    optimizer = torch.optim.Adam(model.parameters(), lr=config["pretrain_learning_rate"])
    batch_buffers = BatchBuffers(config["pretrain_batch_size"], device)
    history = {
        "pretrain_examples": int(len(states_np)),
        "pretrain_train_examples": int(len(train_states_np)),
        "pretrain_eval_examples": int(len(eval_states_np)),
    }

    model.train()
    for epoch in range(config["pretrain_epochs"]):
        order = np.random.permutation(len(train_states_np))
        losses = []
        accuracies = []
        for start in range(0, len(order), config["pretrain_batch_size"]):
            batch_indices = order[start : start + config["pretrain_batch_size"]]
            boards = torch.from_numpy(train_states_np[batch_indices]).to(device=device, dtype=torch.long)
            actions = torch.from_numpy(train_actions_np[batch_indices]).to(device=device, dtype=torch.long)
            batch_states = torch.empty(
                (boards.shape[0], 16, 4, 4), dtype=torch.float32, device=device
            )
            batch_buffers._encode_boards(boards, batch_states)

            loss, accuracy = _pretrain_batch_metrics(model, batch_states, actions)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

            losses.append(loss.item())
            accuracies.append(accuracy)

        history["pretrain_loss"] = float(np.mean(losses))
        history["pretrain_accuracy"] = float(np.mean(accuracies))

        if len(eval_states_np) > 0:
            with torch.no_grad():
                eval_boards = torch.from_numpy(eval_states_np).to(device=device, dtype=torch.long)
                eval_actions = torch.from_numpy(eval_actions_np).to(device=device, dtype=torch.long)
                eval_states = torch.empty(
                    (eval_boards.shape[0], 16, 4, 4), dtype=torch.float32, device=device
                )
                batch_buffers._encode_boards(eval_boards, eval_states)
                eval_loss, eval_accuracy = _pretrain_batch_metrics(model, eval_states, eval_actions)
            history["pretrain_eval_loss"] = float(eval_loss.item())
            history["pretrain_eval_accuracy"] = float(eval_accuracy)

        print(
            f"Pretrain epoch {epoch + 1}/{config['pretrain_epochs']}: "
            f"loss={history['pretrain_loss']:.4f}, acc={history['pretrain_accuracy']:.3f}"
        )

    return history


def _get_process_rss_mb():
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return float(rss) / (1024 * 1024)
        return float(rss) / 1024.0
    except Exception:
        return None


def _estimate_transition_bytes(transition):
    total = sys.getsizeof(transition)
    for item in transition:
        if isinstance(item, np.ndarray):
            total += sys.getsizeof(item) + item.nbytes
        else:
            total += sys.getsizeof(item)
    return total


def get_memory_metrics(replay_buffer, device, memory_debug, sample_size=256):
    metrics = {}

    rss_mb = _get_process_rss_mb()
    if rss_mb is not None:
        metrics["process_rss_mb"] = rss_mb

    if memory_debug and tracemalloc.is_tracing():
        current, peak = tracemalloc.get_traced_memory()
        metrics["python_heap_mb"] = current / (1024 * 1024)
        metrics["python_heap_peak_mb"] = peak / (1024 * 1024)

    if len(replay_buffer) > 0:
        sample_count = min(sample_size, len(replay_buffer))
        sample = replay_buffer.random_transitions(sample_count)
        avg_bytes = sum(_estimate_transition_bytes(item) for item in sample) / sample_count
        metrics["replay_estimated_mb"] = (avg_bytes * len(replay_buffer)) / (1024 * 1024)

    if device.type == "mps" and hasattr(torch, "mps"):
        try:
            metrics["mps_allocated_mb"] = torch.mps.current_allocated_memory() / (1024 * 1024)
            metrics["mps_driver_mb"] = torch.mps.driver_allocated_memory() / (1024 * 1024)
        except RuntimeError:
            pass
    elif device.type == "cuda":
        metrics["cuda_allocated_mb"] = torch.cuda.memory_allocated(device) / (1024 * 1024)
        metrics["cuda_reserved_mb"] = torch.cuda.memory_reserved(device) / (1024 * 1024)

    return metrics


@torch.no_grad()
def evaluate_policy(model, batch_buffers, episodes):
    was_training = model.training
    model.eval()
    scores = []
    max_tiles = []

    for _ in range(episodes):
        game = Game2048()
        state_board = game.get_state()
        done = False
        while not done:
            action = select_action(state_board, 0.0, model, batch_buffers, game)
            state_board, _, done = game.step(action)
        scores.append(game.score)
        max_tiles.append(int(np.max(game.board)))

    if was_training:
        model.train()

    return {
        "eval_score_mean": float(np.mean(scores)),
        "eval_score_median": float(np.median(scores)),
        "eval_max_tile_mean": float(np.mean(max_tiles)),
    }


def main():
    args = parse_args()
    config = build_config()
    demo_paths = resolve_demo_paths(args)
    if args.pretrain_epochs is not None:
        config["pretrain_epochs"] = args.pretrain_epochs
    if args.pretrain_batch_size is not None:
        config["pretrain_batch_size"] = args.pretrain_batch_size
    if args.pretrain_learning_rate is not None:
        config["pretrain_learning_rate"] = args.pretrain_learning_rate
    config["demo_paths"] = demo_paths
    set_seed(config["seed"])
    if config["memory_debug"]:
        tracemalloc.start()

    device = torch.device("mps" if torch.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    run = wandb.init(
        project=config["project"],
        name=config["run_name"],
        config={**config, "device": str(device)},
        mode=os.getenv("WANDB_MODE", "online"),
    )
    cfg = wandb.config

    policy_net = CNN(dueling=cfg.dueling_dqn).to(device)
    target_net = CNN(dueling=cfg.dueling_dqn).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    if cfg.demo_paths and cfg.pretrain_epochs > 0:
        demo_transitions = load_demo_transitions(cfg.demo_paths)
        pretrain_config = {key: cfg[key] for key in cfg.keys()}
        pretrain_metrics = pretrain_from_demos(policy_net, demo_transitions, device, pretrain_config)
        if pretrain_metrics is not None:
            print(
                f"Loaded {pretrain_metrics['pretrain_examples']} demo transitions from "
                f"{len(cfg.demo_paths)} files."
            )
            wandb.log(pretrain_metrics, step=0)
            target_net.load_state_dict(policy_net.state_dict())
        else:
            print("Skipping pretraining: no usable demo transitions found.")

    optimizer = torch.optim.Adam(policy_net.parameters(), lr=cfg.learning_rate)
    replay_buffer = PrioritizedReplayBuffer(
        capacity=cfg.replay_capacity,
        alpha=cfg.per_alpha,
        epsilon=cfg.per_epsilon,
    )
    batch_buffers = BatchBuffers(cfg.batch_size, device)

    episode_rewards = deque(maxlen=100)
    episode_scores = deque(maxlen=100)
    episode_max_tiles = deque(maxlen=100)
    step_count = 0
    start_time = time.time()
    last_checkpoint = start_time
    last_train_metrics = None
    train_step_ms_window = deque(maxlen=100)

    for episode in range(cfg.episodes):
        game = Game2048()
        state_board = game.get_state()
        total_reward = 0.0
        done = False

        while not done:
            epsilon = get_epsilon(step_count, cfg.eps_start, cfg.eps_end, cfg.eps_decay)
            action = select_action(state_board, epsilon, policy_net, batch_buffers, game)

            next_state_board, reward, done = game.step(action)
            next_legal_mask = np.zeros(4, dtype=bool)
            if not done:
                next_legal_mask[get_legal_actions(game)] = True

            replay_buffer.push(state_board, action, reward, next_state_board, done, next_legal_mask)

            if step_count >= cfg.warmup_steps and step_count % cfg.train_every == 0:
                beta = get_per_beta(step_count, cfg.per_beta_start, cfg.per_beta_frames)
                train_step_start = time.perf_counter()
                last_train_metrics = train_step(
                    policy_net,
                    target_net,
                    optimizer,
                    replay_buffer,
                    cfg.batch_size,
                    cfg.gamma,
                    beta,
                    batch_buffers,
                )
                if last_train_metrics is not None:
                    train_step_ms_window.append((time.perf_counter() - train_step_start) * 1000.0)
                    soft_update_target_network(target_net, policy_net, cfg.target_tau)

            state_board = next_state_board
            total_reward += reward
            step_count += 1

        episode_rewards.append(total_reward)
        episode_scores.append(game.score)
        episode_max_tiles.append(int(np.max(game.board)))

        elapsed_total = time.time() - start_time
        steps_per_second = step_count / elapsed_total if elapsed_total > 0 else 0.0
        metrics = {
            "episode": episode,
            "episode_reward": total_reward,
            "episode_score": game.score,
            "episode_max_tile": int(np.max(game.board)),
            "epsilon": epsilon,
            "buffer_size": len(replay_buffer),
            "step_count": step_count,
            "steps_per_second": steps_per_second,
            "reward_mean_100": float(np.mean(episode_rewards)),
            "score_mean_100": float(np.mean(episode_scores)),
            "max_tile_mean_100": float(np.mean(episode_max_tiles)),
            "per_beta": get_per_beta(step_count, cfg.per_beta_start, cfg.per_beta_frames),
        }
        if last_train_metrics is not None:
            metrics["loss"] = last_train_metrics["loss"]
            metrics["td_error_mean"] = last_train_metrics["td_error_mean"]
            metrics["importance_weight_mean"] = last_train_metrics["priority_mean"]
        if train_step_ms_window:
            metrics["train_step_ms"] = float(np.mean(train_step_ms_window))
        if (episode + 1) % cfg.eval_every == 0:
            metrics.update(evaluate_policy(policy_net, batch_buffers, cfg.eval_episodes))
        if cfg.memory_debug and (episode + 1) % cfg.memory_log_every == 0:
            metrics.update(get_memory_metrics(replay_buffer, device, cfg.memory_debug))
        wandb.log(metrics, step=step_count)

        if episode % cfg.log_every == 0:
            now = time.time()
            elapsed = now - last_checkpoint
            print(
                f"Episode {episode}, Total Reward: {total_reward:.1f}, Final Score: {game.score}, "
                f"Max Tile: {int(np.max(game.board))}, Epsilon: {epsilon:.3f}, "
                f"Buffer: {len(replay_buffer)}, Time for last {cfg.log_every} episodes: {elapsed:.1f}s"
            )
            if cfg.memory_debug and (episode + 1) % cfg.memory_log_every == 0:
                memory_metrics = get_memory_metrics(replay_buffer, device, cfg.memory_debug)
                print(
                    "Memory "
                    + ", ".join(f"{name}={value:.1f}MB" for name, value in memory_metrics.items())
                )
            last_checkpoint = now

    print("Training completed!")
    print(f"Average reward over last 100 episodes: {np.mean(episode_rewards):.1f}")
    print(f"Max score achieved: {max(episode_scores)}")

    artifact_path = "policy_net.pt"
    torch.save(policy_net.state_dict(), artifact_path)
    wandb.save(artifact_path)
    run.finish()


if __name__ == "__main__":
    main()
