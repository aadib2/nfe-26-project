
import argparse

import numpy as np
import torch

from config import (
    SEED, NUM_EPISODES, EVAL_EPISODES,
    ALPHA, GAMMA, EPS_START, EPS_MIN, EPS_DECAY, DEVICE,
)
from env import seed_everything, make_env
from q_learning_agent import QLearningAgent, q_learning_training_loop
from dqn_agent import DQNAgent, dqn_training_loop
from analyze import evaluate_policy, plot_training_curves, plot_episode_durations


def main(agent_name="q"):
    seed_everything(SEED)
    torch.manual_seed(SEED)
    env = make_env(SEED)
    rng = np.random.default_rng(SEED)

    if agent_name == "q":
        agent = QLearningAgent(ALPHA, GAMMA, EPS_START, EPS_MIN, EPS_DECAY, rng)
        train = q_learning_training_loop
    else:
        print(f"Training DQN on {DEVICE}")
        agent = DQNAgent(rng)
        train = dqn_training_loop

    returns, lengths, epsilons = train(agent, env, NUM_EPISODES)

    # evaluate the greedy policy on a separate env
    results = evaluate_policy(make_env(SEED + 1), agent, EVAL_EPISODES)

    print(f"Train: last-100 mean return = {np.mean(returns[-100:]):.2f}, "
          f"mean length = {np.mean(lengths[-100:]):.1f}")
    print(f"Eval ({EVAL_EPISODES} eps): mean return = {results['mean_return']:.2f} "
          f"± {results['std_return']:.2f}, mean length = {results['mean_length']:.1f}, "
          f"success rate = {results['success_rate']:.2%}")

    plot_training_curves(returns, epsilons, name=agent_name)
    plot_episode_durations(lengths, name=agent_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=["q", "dqn"], default="q")
    main(parser.parse_args().agent)
