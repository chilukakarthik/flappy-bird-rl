# Flappy Bird DQN Agent

Deep Q-Network (DQN) agent trained in PyTorch to play `FlappyBird-v0` (`flappy-bird-gymnasium`) using experience replay and a fixed target network.

## Overview

- **Environment:** `FlappyBird-v0` with `use_lidar=False` (12-feature state vector: bird height, velocity, and pipe gap coordinates; 2 actions: do nothing or flap)
- **Model (`dqn.py`):** 2-hidden-layer MLP (`12 -> 256 -> 256 -> 2`) with ReLU activations
- **Algorithm (`agent.py`, `experience_replay.py`):**
  - Uniform Experience Replay buffer (`ReplayMemory`)
  - Per-step mini-batch training with Adam optimizer and MSE loss
  - Epsilon-greedy exploration with per-episode exponential decay
  - Periodic policy-to-target network weight synchronization
  - Best-reward checkpointing (`runs/flappybirdv0.pt`) and reward logging (`runs/flappybirdv0.log`)

## Project Structure

```text
.
├── agent.py               # DQN training and evaluation loop
├── dqn.py                 # Neural network architecture
├── experience_replay.py   # Replay memory buffer
├── parameters.yaml        # Hyperparameter configuration
└── runs/
    ├── flappybirdv0.pt    # Trained model weights
    └── flappybirdv0.log   # Best-reward training log
```

## Hyperparameters (`parameters.yaml`)

| Parameter | Value |
| :--- | :--- |
| Learning Rate (`alpha`) | `0.0001` |
| Discount Factor (`gamma`) | `0.99` |
| Epsilon Schedule | `1.0` -> `0.01` (`decay = 0.999` / episode) |
| Replay Memory Size | `100,000` |
| Mini-Batch Size | `32` |
| Target Network Sync Rate | `1,000` steps |
| Reward Threshold | `1,000` |

## Results

- **Best Training Reward:** `274.60` at episode 6,856 (`epsilon = 0.01`)
- **Test Performance (`epsilon = 0`):** Cleared **201+ pipes** in a single run using `runs/flappybirdv0.pt`

<p align="center">
  <img src="assets/gameplay.gif" alt="Flappy Bird DQN Gameplay" width="280"/>
</p>
## Usage

**Train:**
```bash
python agent.py flappybirdv0 --train
```

**Test (rendered):**
```bash
python agent.py flappybirdv0
```