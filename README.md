# Rizon4s MuJoCo Reinforcement Learning

Goal-conditioned reinforcement learning benchmark for the **Flexiv Rizon4s** robot in MuJoCo.

This project provides pick-and-place environments using both **Dense** and **Sparse** rewards together with **HER (Hindsight Experience Replay)** using **SAC** and **TQC**.

---

## Features

- Flexiv Rizon4s MuJoCo environment
- Goal-conditioned Reinforcement Learning
- Hindsight Experience Replay (HER)
- Soft Actor-Critic (SAC)
- Truncated Quantile Critics (TQC)
- Dense reward
- Sparse reward
- Fixed-task training
- Random-task training
- TensorBoard logging
- Video recording during evaluation

---

## Repository Structure

```
.
├── panda_mujoco_gym/
│   ├── envs/
│   ├── assets/
│   └── ...
│
├── panda_rl/
│   ├── Rizon4sPickAndPlaceDense/
│   │   ├── SAC/
│   │   └── TQC/
│   │
│   └── Rizon4sPickAndPlaceSparse/
│       ├── SAC/
│       └── TQC/
│
├── requirements.txt
├── pyproject.toml
└── README.md
```

---
# Installation

Clone the repository

```bash
git clone https://github.com/<YOUR_USERNAME>/rizon4s-mujoco-rl.git

cd rizon4s-mujoco-rl
```

Install

```bash
pip install -e .
```

---

# Available Environments

```
Rizon4sPickAndPlaceDense-v0
Rizon4sPickAndPlaceSparse-v0
```

---

# Dense Reward

The dense reward is

```
reward = -||achieved_goal - desired_goal||
```

The reward continuously increases as the object approaches the goal.

---

# Sparse Reward

The sparse reward is

```
reward = 0    if distance < threshold
reward = -1   otherwise
```

Only successful completion receives a non-negative reward.

---

# Training

## Dense SAC + HER

### Fixed Task

```bash
python3 panda_rl/Rizon4sPickAndPlaceDense/SAC/train_sac_her.py \
    --env-id Rizon4sPickAndPlaceDense-v0 \
    --fixed-task \
    --total-timesteps 200000
```

### Random Task

```bash
python3 panda_rl/Rizon4sPickAndPlaceDense/SAC/train_sac_her.py \
    --env-id Rizon4sPickAndPlaceDense-v0 \
    --total-timesteps 1000000
```

---

## Dense TQC + HER

### Fixed Task

```bash
python3 panda_rl/Rizon4sPickAndPlaceDense/TQC/train_tqc_her.py \
    --env-id Rizon4sPickAndPlaceDense-v0 \
    --fixed-task \
    --total-timesteps 200000
```

### Random Task

```bash
python3 panda_rl/Rizon4sPickAndPlaceDense/TQC/train_tqc_her.py \
    --env-id Rizon4sPickAndPlaceDense-v0 \
    --total-timesteps 1000000
```

---

## Sparse SAC + HER

### Fixed Task

```bash
python3 panda_rl/Rizon4sPickAndPlaceSparse/SAC/train_sac_her.py \
    --env-id Rizon4sPickAndPlaceSparse-v0 \
    --fixed-task \
    --total-timesteps 200000
```

### Random Task

```bash
python3 panda_rl/Rizon4sPickAndPlaceSparse/SAC/train_sac_her.py \
    --env-id Rizon4sPickAndPlaceSparse-v0 \
    --total-timesteps 1000000
```

---

## Sparse TQC + HER

### Fixed Task

```bash
python3 panda_rl/Rizon4sPickAndPlaceSparse/TQC/train_tqc_her.py \
    --env-id Rizon4sPickAndPlaceSparse-v0 \
    --fixed-task \
    --total-timesteps 200000
```

### Random Task

```bash
python3 panda_rl/Rizon4sPickAndPlaceSparse/TQC/train_tqc_her.py \
    --env-id Rizon4sPickAndPlaceSparse-v0 \
    --total-timesteps 1000000
```

---

# Evaluation

## Dense SAC

```bash
python3 panda_rl/Rizon4sPickAndPlaceDense/SAC/test_sac_her.py \
    --model runs/rizon_pick_place_dense_sac_random/models/final_model.zip \
    --episodes 10 \
    --render
```

---

## Dense TQC

```bash
python3 panda_rl/Rizon4sPickAndPlaceDense/TQC/test_tqc_her.py \
    --model runs/rizon_pick_place_dense_tqc_random/models/final_model.zip \
    --episodes 10 \
    --render
```

---

## Sparse SAC

```bash
python3 panda_rl/Rizon4sPickAndPlaceSparse/SAC/test_sac_her.py \
    --model runs/rizon_pick_place_sparse_sac_random/models/final_model.zip \
    --episodes 10 \
    --render
```

---

## Sparse TQC

```bash
python3 panda_rl/Rizon4sPickAndPlaceSparse/TQC/test_tqc_her.py \
    --model runs/rizon_pick_place_sparse_random/models/final_model.zip \
    --episodes 10 \
    --render
```

---

# Observation

The observation dictionary consists of

- `observation`
  - Robot joint state
  - End-effector state
  - Gripper state
  - Object state

- `achieved_goal`
  - Current object position

- `desired_goal`
  - Target object position

---

# Action Space

Continuous action

```
[dx, dy, dz, gripper]
```

where

- `dx` : end-effector x displacement
- `dy` : end-effector y displacement
- `dz` : end-effector z displacement
- `gripper` : open/close command

---

# Algorithms

| Algorithm | HER | Reward |
|-----------|-----|--------|
| SAC | ✓ | Dense |
| SAC | ✓ | Sparse |
| TQC | ✓ | Dense |
| TQC | ✓ | Sparse |

---

# Output

Training results are automatically saved to

```
runs/
```

including

- trained models
- TensorBoard logs
- evaluation statistics

---

# Citation

If you use this repository in your research, please cite the repository and the original HER, SAC, and TQC papers.
