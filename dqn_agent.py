"""Code for MLP-based DQN Agent
Note: This is adapted from: https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html
"""

import random
from collections import namedtuple, deque

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from config import (
    DEVICE, N_ACTIONS, N_STATES, GAMMA, EPS_DECAY, EPS_MIN, EPS_START,
    BATCH_SIZE, TAU, LR, REPLAY_CAPACITY,
)
# The training loop only needs select_action / update / decay_epsilon, so DQN reuses
# the exact same loop as Q-learning (guarantees both agents train under identical conditions).
from q_learning_agent import q_learning_training_loop as dqn_training_loop

Transition = namedtuple('Transition',
                        ('state', 'action', 'next_state', 'reward', 'terminated'))

# replay buffer object
class ReplayMemory(object):

    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        """Save a transition"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


class DQN(nn.Module):

    def __init__(self, n_observations, n_actions):
        super(DQN, self).__init__()
        self.layer1 = nn.Linear(n_observations, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, n_actions)

    # Called with either one element to determine next action, or a batch
    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)


def one_hot_batch(states):
    """states: LongTensor of state indices -> float one-hot input for the network."""
    return F.one_hot(states, N_STATES).float()


class DQNAgent:
    """MLP DQN agent with the same interface as QLearningAgent
    (select_action / update / decay_epsilon), so both share one training loop."""

    def __init__(self, rng):
        self.rng = rng
        self.epsilon = EPS_START  # decayed once per episode, same schedule as Q-learning
        self.policy_net = DQN(N_STATES, N_ACTIONS).to(DEVICE)
        self.target_net = DQN(N_STATES, N_ACTIONS).to(DEVICE)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.AdamW(self.policy_net.parameters(), lr=LR, amsgrad=True)
        self.memory = ReplayMemory(REPLAY_CAPACITY)

    def select_action(self, state, greedy=False):
        """Epsilon-greedy action (always greedy if greedy=True). `state` is an int index."""
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        with torch.no_grad():
            s = one_hot_batch(torch.tensor([state], device=DEVICE))
            # argmax over the action dimension -> the action with the largest expected reward
            return int(self.policy_net(s).argmax(1).item())

    def update(self, state, action, reward, next_state, terminated):
        # Store the transition in memory
        self.memory.push(state, action, next_state, reward, terminated)

        # Perform one step of the optimization (on the policy network)
        self.optimize_model()

        # Soft update of the target network's weights
        # θ′ ← τ θ + (1 −τ )θ′
        target_net_state_dict = self.target_net.state_dict()
        policy_net_state_dict = self.policy_net.state_dict()
        for key in policy_net_state_dict:
            target_net_state_dict[key] = policy_net_state_dict[key]*TAU + target_net_state_dict[key]*(1-TAU)
        self.target_net.load_state_dict(target_net_state_dict)

    def decay_epsilon(self):
        self.epsilon = max(EPS_MIN, self.epsilon * EPS_DECAY)

    # performs a single step of the optimization. 1. sample batch, 2. convert to tensors 3. compute Q-values for all next states
    # 4. compute huber loss 5. perform gradient update
    def optimize_model(self):
        if len(self.memory) < BATCH_SIZE:
            return
        transitions = self.memory.sample(BATCH_SIZE)
        # Transpose the batch: converts batch-array of Transitions to Transition of batch-arrays.
        batch = Transition(*zip(*transitions))

        state_batch = torch.tensor(batch.state, device=DEVICE)
        action_batch = torch.tensor(batch.action, device=DEVICE).unsqueeze(1)
        reward_batch = torch.tensor(batch.reward, dtype=torch.float32, device=DEVICE)
        next_state_batch = torch.tensor(batch.next_state, device=DEVICE)
        terminated_batch = torch.tensor(batch.terminated, dtype=torch.float32, device=DEVICE)

        # Compute Q(s_t, a) - the model computes Q(s_t), then we select the
        # columns of actions taken.
        state_action_values = self.policy_net(one_hot_batch(state_batch)).gather(1, action_batch)

        # Compute V(s_{t+1}) using the "older" target_net. Terminal transitions get 0
        # (only true termination, not time-limit truncation, stops bootstrapping).
        with torch.no_grad():
            next_state_values = self.target_net(one_hot_batch(next_state_batch)).max(1).values
            next_state_values = next_state_values * (1.0 - terminated_batch)
        # Compute the expected Q values
        expected_state_action_values = (next_state_values * GAMMA) + reward_batch

        # Compute Huber loss
        criterion = nn.SmoothL1Loss()
        loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

        # Optimize the model
        self.optimizer.zero_grad()
        loss.backward()
        # In-place gradient clipping
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        self.optimizer.step()
