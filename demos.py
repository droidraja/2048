from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ACTION_LABELS = {
    0: "up",
    1: "down",
    2: "left",
    3: "right",
}

KEY_TO_ACTION = {
    "w": 0,
    "s": 1,
    "a": 2,
    "d": 3,
}


@dataclass
class DemoTransition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    next_legal_mask: np.ndarray
    score_gain: int


def build_demo_transition(state, action, reward, next_state, done, next_legal_mask, score_gain):
    return DemoTransition(
        state=np.array(state, dtype=np.int32, copy=True),
        action=int(action),
        reward=float(reward),
        next_state=np.array(next_state, dtype=np.int32, copy=True),
        done=bool(done),
        next_legal_mask=np.array(next_legal_mask, dtype=bool, copy=True),
        score_gain=int(score_gain),
    )


def ensure_demo_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_demo_episode(path, transitions, metadata):
    payload = {
        "transitions": transitions,
        "metadata": dict(metadata),
    }
    with Path(path).open("wb") as handle:
        pickle.dump(payload, handle)


def load_demo_file(path):
    with Path(path).open("rb") as handle:
        payload = pickle.load(handle)
    transitions = payload.get("transitions", [])
    metadata = payload.get("metadata", {})
    return transitions, metadata


def load_demo_transitions(paths):
    transitions = []
    for path in paths:
        file_transitions, _ = load_demo_file(path)
        transitions.extend(file_transitions)
    return transitions
