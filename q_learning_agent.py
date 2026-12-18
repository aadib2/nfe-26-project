"""Code for Tabular Q-Learning agent"""

import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from pathlib import Path

from env import seed_everything, make_env
from config import N_STATES, N_ACTIONS, SEED


class QLearningAgent:
    """Tabular Q-learning agent with epsilon-greedy exploration."""

    def __init__(self, alpha, gamma, epsilon_start, epsilon_min, epsilon_decay, rng):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = rng
        self.Q = np.zeros((N_STATES, N_ACTIONS))

    def select_action(self, state, greedy=False):
        """Return an action using epsilon-greedy selection (always greedy if greedy=True)."""
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))  # random action
        return int(np.argmax(self.Q[state]))  # greedy action according to Q

    def update(self, state, action, reward, next_state, terminated):
        """Q-learning update. Only a true terminal state stops bootstrapping."""
        if terminated:
            target = reward  # terminal transition
        else:
            target = reward + self.gamma * np.max(self.Q[next_state])  # non-terminal (incl. time-limit truncation)

        td_error = target - self.Q[state, action]
        self.Q[state, action] += self.alpha * td_error

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def q_learning_training_loop(agent, env, num_episodes):
    episode_returns = []
    episode_lengths = []
    epsilon_history = []

    for episode in range(num_episodes):

        # no per-episode seed: make_env(seed) already seeded the env's RNG once
        state, info = env.reset()

        total_reward = 0.0
        steps = 0

        terminated = False
        truncated = False

        while not (terminated or truncated):

            # 1. Select action using epsilon-greedy exploration
            action = agent.select_action(state)

            # 2. Interact with the environment
            next_state, reward, terminated, truncated, info = env.step(action)

            # 3. Q-learning update
            agent.update(state, action, reward, next_state, terminated)

            state = next_state

            total_reward += reward
            steps += 1

        # 4. Decay epsilon
        agent.decay_epsilon()

        episode_returns.append(total_reward)
        episode_lengths.append(steps)
        epsilon_history.append(agent.epsilon)

    return episode_returns, episode_lengths, epsilon_history


if __name__ == "__main__":
    # setup
    seed_everything(SEED)
    env = make_env(SEED)

    # debugging, verifying everything works
    print("Observation space:", env.observation_space)
    print("Action space:", env.action_space)

    observation, info = env.reset(seed=42)
    print("Initial observation:", observation)
    print(env.render())

