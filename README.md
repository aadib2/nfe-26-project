# nfe-26-project
Final Project as part of Naval Fall Engagement 2026 in AI &amp; Reinforcement Learning

## Topic: Taxi-v4 from Gymnasium: Comparing Q-Learning vs DQN

Objectives:
1. Implement tabular Q-learning
2. Implement a small MLP-based DQN
3. Compare learning stability and speed

## What's in this repo

| File | Purpose |
|---|---|
| `config.py` | All constants and hyperparameters (environment, seeds, episodes, Q-learning and DQN settings). Edit here and re-run. |
| `env.py` | `make_env(seed)` for Taxi-v4, `seed_everything`, and a one-hot state encoder. |
| `q_learning_agent.py` | `QLearningAgent` (tabular Q-table, epsilon-greedy) and the shared training loop. |
| `dqn_agent.py` | `DQNAgent`: small MLP (500 -> 128 -> 128 -> 6) on one-hot states, replay buffer, soft-updated target network. Same interface as the Q-learning agent, so both use one training loop. |
| `analyze.py` | Greedy policy evaluation, multi-seed comparison figures and the summary table. |
| `main.py` | Entry point: trains an agent over several seeds and saves one `results/{agent}_seed{N}.npz` per run. |
| `results/` | Saved runs, comparison figures (`compare_returns.png`, `compare_durations.png`) and `summary.csv`. |

Both agents use the same discount factor, epsilon schedule (decayed per episode), 200-step episode cap and greedy evaluation protocol, so the comparison is on equal footing.

## Setup

Requires [uv](https://docs.astral.sh/uv/) (it will download Python 3.14 if needed).

```bash
git clone https://github.com/aadib2/nfe-26-project.git
cd nfe-26-project
uv sync
```

**Device:** the DQN uses CUDA automatically when it is available. To force CPU, set this before running:

```bash
export NFE_DEVICE=cpu
```

## Running the experiments

```bash
# train 5 seeds per agent (seeds 123-127); Q-learning takes seconds, DQN minutes
uv run python main.py --agent q
uv run python main.py --agent dqn

# build the comparison figures and summary table from the saved runs
uv run python main.py --compare
```

Options: `--seeds N` (default 5) and `--episodes N` (default 3000). Hyperparameters live in `config.py`.

Outputs in `results/`: `compare_returns.png`, `compare_durations.png`, `summary.csv`, and a markdown table printed to the terminal.

## Running in JupyterLab / JupyterHub

Register the project environment as a kernel (run from the repo root):

```bash
uv add --dev ipykernel
uv run ipython kernel install --user --env VIRTUAL_ENV $(pwd)/.venv --name=nfe-26 --display-name "NFE-26 (Taxi)"
```

Then select the "NFE-26 (Taxi)" kernel and, from a notebook whose working directory is the repo root:

```python
from main import run_seeds
from analyze import make_comparison

run_seeds("q")
run_seeds("dqn")
make_comparison()
```

The pinned PyTorch build uses CUDA 13 packages, so the host driver must support CUDA 13 to use the GPU.
