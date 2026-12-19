"""Shared constants and hyperparameters. Edit values here and re-run main.py."""
import os
# Set NFE_DEVICE=cpu to force CPU. Needed on this local WSL box, where CUDA probing segfaults
# in torch autograd; CUDA must be hidden *before* torch is imported. Leave unset on the GPU hub.
if os.environ.get("NFE_DEVICE", "").lower() == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch

# environment
ENV_ID = "Taxi-v4"
N_STATES = 500  # 25 taxi positions * 5 passenger locations * 4 destinations
N_ACTIONS = 6  # south, north, east, west, pickup, dropoff
MAX_EPISODE_STEPS = 200  # Taxi's default truncation limit

# run settings
SEED = 123
NUM_EPISODES = 3000
EVAL_EPISODES = 100
RESULTS_DIR = "results"
NUM_SEEDS = 5  # seeds per agent: SEED, SEED+1, ...
SOLVE_THRESHOLD = 0  # 100-episode avg training return counted as "solved" (positive avg; training return is capped ~5 by eps floor)

# Q-learning hyperparameters
ALPHA = 0.1
GAMMA = 0.95
EPS_START = 1.0
EPS_MIN = 0.05
EPS_DECAY = 0.995

# device for dqn training
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# DQN hyperparams
BATCH_SIZE = 128
TAU = 0.005 # update rate of target network
LR = 3e-4 # LR for AdamW optimizer
REPLAY_CAPACITY = 10000 # max transitions kept in the replay buffer