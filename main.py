
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from config import (
    SEED, NUM_EPISODES, EVAL_EPISODES, NUM_SEEDS, RESULTS_DIR,
    ALPHA, GAMMA, EPS_START, EPS_MIN, EPS_DECAY, DEVICE,
)
from env import seed_everything, make_env
from q_learning_agent import QLearningAgent, q_learning_training_loop
from dqn_agent import DQNAgent, dqn_training_loop
from analyze import evaluate_policy, make_comparison


def watch(agent, seed, episodes=3):
    """Run greedy episodes of a trained agent in a live window."""
    env = make_env(seed + 1, render_mode="human")
    try:
        for ep in range(episodes):
            state, _ = env.reset(seed=20000 + ep)
            total_reward, steps = 0.0, 0
            terminated = truncated = False
            while not (terminated or truncated):
                action = agent.select_action(state, greedy=True)
                state, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward
                steps += 1
            print(f"Watch episode {ep + 1}/{episodes}: return = {total_reward:.0f}, steps = {steps}")
    finally:
        env.close()


def main(agent_name="q", seed=SEED, num_episodes=NUM_EPISODES, watch_episodes=0):
    seed_everything(seed)
    torch.manual_seed(seed)
    env = make_env(seed)
    rng = np.random.default_rng(seed)

    if agent_name == "q":
        agent = QLearningAgent(ALPHA, GAMMA, EPS_START, EPS_MIN, EPS_DECAY, rng)
        train = q_learning_training_loop
    else:
        print(f"Training DQN on {DEVICE}")
        agent = DQNAgent(rng)
        train = dqn_training_loop

    start = time.perf_counter()
    returns, lengths, epsilons = train(agent, env, num_episodes)
    wall_time = time.perf_counter() - start

    # evaluate the greedy policy on a separate env
    results = evaluate_policy(make_env(seed + 1), agent, EVAL_EPISODES)

    print(f"[{agent_name} seed={seed}] {wall_time:.1f}s, {sum(lengths)} env steps")
    print(f"Train: last-100 mean return = {np.mean(returns[-100:]):.2f}, "
          f"mean length = {np.mean(lengths[-100:]):.1f}")
    print(f"Eval ({EVAL_EPISODES} eps): mean return = {results['mean_return']:.2f} "
          f"± {results['std_return']:.2f}, mean length = {results['mean_length']:.1f}, "
          f"success rate = {results['success_rate']:.2%}")

    # one file per (agent, seed) so finished runs survive a crash / timeout
    Path(RESULTS_DIR).mkdir(exist_ok=True)
    path = Path(RESULTS_DIR) / f"{agent_name}_seed{seed}.npz"
    np.savez(
        path, seed=seed, returns=returns, lengths=lengths, epsilons=epsilons,
        wall_time=wall_time, total_steps=sum(lengths),
        eval_mean_return=results["mean_return"], eval_std_return=results["std_return"],
        eval_mean_length=results["mean_length"], eval_success_rate=results["success_rate"],
    )
    print(f"Saved {path}")

    if watch_episodes > 0:
        watch(agent, seed, watch_episodes)


def run_seeds(agent_name, num_seeds=NUM_SEEDS, num_episodes=NUM_EPISODES, watch_episodes=0):
    for i in range(num_seeds):
        main(agent_name, SEED + i, num_episodes, watch_episodes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=["q", "dqn"], default="q")
    parser.add_argument("--seeds", type=int, default=NUM_SEEDS)
    parser.add_argument("--episodes", type=int, default=NUM_EPISODES)
    parser.add_argument("--compare", action="store_true",
                        help="build comparison figures + summary table from saved runs")
    parser.add_argument("--watch", type=int, nargs="?", const=3, default=0, metavar="N",
                        help="after each run, show N greedy episodes in a live window (default 3)")
    args = parser.parse_args()
    if args.compare:
        make_comparison()
    else:
        run_seeds(args.agent, args.seeds, args.episodes, args.watch)
