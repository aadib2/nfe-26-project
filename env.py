"""Shared environment helpers for the Taxi-v4 Q-learning vs. DQN comparison."""

import random

import gymnasium as gym
import numpy as np

from config import ENV_ID, N_STATES


def seed_everything(seed: int) -> None:
    """Seed python and numpy RNGs (call torch.manual_seed separately in the DQN code)."""
    random.seed(seed)
    np.random.seed(seed)


def make_env(seed: int | None = None, render_mode: str = "rgb_array") -> gym.Env:
    """Create a Taxi-v4 env and seed its RNG via the first reset.

    Use render_mode="human" to open a live pygame window (for watching a trained agent).

    Use separate instances for training and evaluation so evaluation episodes
    never disturb the training env's RNG stream.
    """
    env = gym.make(ENV_ID, render_mode=render_mode)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


def one_hot(state: int, n_states: int = N_STATES) -> np.ndarray:
    """One-hot encode a discrete state for the DQN input (float32)."""
    x = np.zeros(n_states, dtype=np.float32)
    x[state] = 1.0
    return x
