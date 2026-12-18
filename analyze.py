"""Helpers and functions for plotting results + summary tables"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from config import RESULTS_DIR

def plot_training_curves(episode_returns, epsilon_history, name="q_learning"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(episode_returns, alpha=0.3, label="episode return")
    ma = moving_average(episode_returns)
    ax1.plot(np.arange(len(ma)) + 99, ma, label="100-episode moving avg")
    ax1.set(xlabel="episode", ylabel="return", title="Training return")
    ax1.legend()

    ax2.plot(epsilon_history)
    ax2.set(xlabel="episode", ylabel="epsilon", title="Epsilon decay")

    Path(RESULTS_DIR).mkdir(exist_ok=True)
    path = Path(RESULTS_DIR) / f"{name}_training.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


# function for evaluating policy?
def evaluate_policy(env, agent, num_episodes=100):

    returns = []
    lengths = []
    successes = 0
    hazards = 0

    for episode in range(num_episodes):

        state, info = env.reset(seed=10000 + episode)

        total_reward = 0.0
        steps = 0

        terminated = False
        truncated = False

        while not (terminated or truncated):
            # Select the greedy action.
            action = agent.select_action(state, greedy=True)

            next_state, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            steps += 1
            state = next_state

        # Determine whether this episode succeeded or
        # terminated because the agent reached the hazard.
        if (terminated):
          successes += 1
        else:
          hazards += 1

        returns.append(total_reward)
        lengths.append(steps)

    return {
        "mean_return": np.mean(returns),
        "std_return": np.std(returns),
        "mean_length": np.mean(lengths),
        "success_rate": successes / num_episodes,
        "hazard_rate": hazards / num_episodes,
        "returns": returns,
        "lengths": lengths,
    }

def plot_episode_durations(episode_lengths, name="q_learning"):
    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(episode_lengths, alpha=0.3, label="episode duration")
    # Take 100 episode averages and plot them too
    if len(episode_lengths) >= 100:
        ma = moving_average(episode_lengths)
        ax.plot(np.arange(len(ma)) + 99, ma, label="100-episode moving avg")
    ax.set(xlabel="episode", ylabel="duration (steps)", title="Training episode duration")
    ax.legend()

    Path(RESULTS_DIR).mkdir(exist_ok=True)
    path = Path(RESULTS_DIR) / f"{name}_durations.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


# helpers
def moving_average(values, window=100):
    values = np.asarray(values)
    return np.convolve(
        values,
        np.ones(window) / window,
        mode="valid"
    )