"""Helpers and functions for plotting results + summary tables"""
import csv
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from config import RESULTS_DIR, SOLVE_THRESHOLD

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


# ---------------------------------------------------------------------------
# Multi-seed comparison: figures + summary table
# ---------------------------------------------------------------------------
COLORS = {"q": "#257de0", "dqn": "#f47230"}  # categorical slots 1 (blue) and 2 (orange)
LABELS = {"q": "Q-learning", "dqn": "DQN"}
WINDOW = 100


def load_runs(agent_name):
    """Load every saved seed for an agent (results/{agent}_seed*.npz)."""
    runs = []
    for f in sorted(Path(RESULTS_DIR).glob(f"{agent_name}_seed*.npz")):
        d = np.load(f)
        runs.append({k: d[k] for k in d.files})
    return runs


def _ma_stack(runs, key):
    """Moving average of per-episode `key` for each seed -> array (n_seeds, n_points)."""
    mas = [moving_average(r[key], WINDOW) for r in runs]
    n = min(len(m) for m in mas)
    return np.stack([m[:n] for m in mas])


def _band(ax, x, ys, agent):
    mean, std = ys.mean(axis=0), ys.std(axis=0)
    ax.plot(x, mean, color=COLORS[agent], lw=2, label=LABELS[agent])
    ax.fill_between(x, mean - std, mean + std, color=COLORS[agent], alpha=0.2, lw=0)


def _style(ax, xlabel, ylabel, title):
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(alpha=0.3, lw=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _save(fig, name):
    Path(RESULTS_DIR).mkdir(exist_ok=True)
    path = Path(RESULTS_DIR) / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def plot_compare_returns(all_runs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for agent, runs in all_runs.items():
        ma = _ma_stack(runs, "returns")
        n = ma.shape[1]
        _band(ax1, np.arange(n) + WINDOW - 1, ma, agent)

        # same curves against cumulative env steps, interpolated onto a common grid
        steps = [np.cumsum(r["lengths"])[WINDOW - 1:WINDOW - 1 + n] for r in runs]
        grid = np.linspace(max(s[0] for s in steps), min(s[-1] for s in steps), 300)
        ys = np.stack([np.interp(grid, s, m) for s, m in zip(steps, ma)])
        _band(ax2, grid, ys, agent)

    ax1.axhline(SOLVE_THRESHOLD, color="#666666", lw=1, ls="--")
    ax2.axhline(SOLVE_THRESHOLD, color="#666666", lw=1, ls="--")
    _style(ax1, "episode", "return (100-episode avg)", "Training return per episode")
    _style(ax2, "environment steps", "return (100-episode avg)", "Training return per environment step")
    ax1.legend(frameon=False)
    _save(fig, "compare_returns.png")


def plot_compare_durations(all_runs):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.5), gridspec_kw={"width_ratios": [2, 1, 1]})
    for agent, runs in all_runs.items():
        ma = _ma_stack(runs, "lengths")
        _band(ax1, np.arange(ma.shape[1]) + WINDOW - 1, ma, agent)
    _style(ax1, "episode", "duration in steps (100-episode avg)", "Training episode duration")
    ax1.legend(frameon=False)

    for ax, key, ylabel, title in (
        (ax2, "total_steps", "environment steps", "Total training steps"),
        (ax3, "wall_time", "seconds", "Training wall-clock time"),
    ):
        for i, (agent, runs) in enumerate(all_runs.items()):
            vals = np.array([float(r[key]) for r in runs])
            ax.bar(i, vals.mean(), yerr=vals.std(), capsize=4, width=0.6, color=COLORS[agent])
        ax.set_xticks(range(len(all_runs)), [LABELS[a] for a in all_runs])
        _style(ax, "", ylabel, title)
    _save(fig, "compare_durations.png")


def _ms(values):
    """(mean, sample std) over seeds; NaN if empty. Sample std (ddof=1) when n > 1."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return np.nan, np.nan
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def summarize(runs):
    """One summary row (dict of mean/std over seeds) for an agent's runs."""
    eps_to, steps_to, time_to = [], [], []
    for r in runs:
        ma = moving_average(r["returns"], WINDOW)
        hit = np.flatnonzero(ma >= SOLVE_THRESHOLD)
        if len(hit):
            i = hit[0] + WINDOW - 1  # index of the episode that completes the window
            steps = np.cumsum(r["lengths"])[i]
            eps_to.append(i + 1)
            steps_to.append(steps)
            # wall-clock per episode isn't logged: estimate from the run's average seconds/step
            time_to.append(steps * float(r["wall_time"]) / float(r["total_steps"]))
    cols = {
        "episodes_to_threshold": eps_to,
        "steps_to_threshold": steps_to,
        "est_time_to_threshold_s": time_to,
        "final_train_return": [np.mean(r["returns"][-WINDOW:]) for r in runs],
        "eval_return": [float(r["eval_mean_return"]) for r in runs],
        "eval_success_rate": [float(r["eval_success_rate"]) for r in runs],
        "total_steps": [float(r["total_steps"]) for r in runs],
        "wall_time_s": [float(r["wall_time"]) for r in runs],
    }
    row = {"n_seeds": len(runs), "seeds_reached_threshold": len(eps_to)}
    for name, vals in cols.items():
        row[f"{name}_mean"], row[f"{name}_std"] = _ms(vals)
    return row


def write_summary(all_runs):
    rows = {agent: summarize(runs) for agent, runs in all_runs.items()}
    Path(RESULTS_DIR).mkdir(exist_ok=True)
    path = Path(RESULTS_DIR) / "summary.csv"
    fields = ["agent"] + list(next(iter(rows.values())).keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for agent, row in rows.items():
            w.writerow({"agent": LABELS[agent], **row})
    print(f"Saved {path}")

    # markdown version for pasting into the report
    def fmt(row, name, nd=1):
        m, s = row[f"{name}_mean"], row[f"{name}_std"]
        return "n/a" if np.isnan(m) else f"{m:.{nd}f} ± {s:.{nd}f}"

    metrics = [
        ("Episodes to threshold", "episodes_to_threshold", 0),
        ("Env steps to threshold", "steps_to_threshold", 0),
        ("Est. time to threshold (s)", "est_time_to_threshold_s", 1),
        ("Final train return (last 100)", "final_train_return", 2),
        ("Greedy eval return", "eval_return", 2),
        ("Eval success rate", "eval_success_rate", 3),
        ("Total env steps", "total_steps", 0),
        ("Wall-clock time (s)", "wall_time_s", 1),
    ]
    agents = list(rows)
    print("\n| Metric | " + " | ".join(LABELS[a] for a in agents) + " |")
    print("|---|" + "---|" * len(agents))
    print("| Seeds reaching threshold | " + " | ".join(
        f"{rows[a]['seeds_reached_threshold']}/{rows[a]['n_seeds']}" for a in agents) + " |")
    for label, name, nd in metrics:
        print(f"| {label} | " + " | ".join(fmt(rows[a], name, nd) for a in agents) + " |")
    print(f"\nThreshold = {SOLVE_THRESHOLD} (100-episode avg training return); values are mean ± sample std over seeds.")


def make_comparison():
    """Build both comparison figures and the summary table from saved runs."""
    all_runs = {a: load_runs(a) for a in ("q", "dqn")}
    all_runs = {a: r for a, r in all_runs.items() if r}
    if not all_runs:
        raise SystemExit(f"No runs found in {RESULTS_DIR}/ - run main.py first")
    plot_compare_returns(all_runs)
    plot_compare_durations(all_runs)
    write_summary(all_runs)
