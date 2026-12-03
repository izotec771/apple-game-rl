# Apple Game RL

A deep reinforcement learning project for solving the Apple Game using Maskable PPO and an action-centric neural network architecture.

The objective is to learn generalizable decision-making strategies rather than memorize solutions to individual maps.

## Game Environment

- 17 × 10 grid containing 170 apples numbered from 1 to 9.
- Select a rectangular region whose numbers sum to 10.
- Each removed apple contributes one point.
- All generated maps have at least one complete solution.
- The agent must learn an appropriate sequence of actions to achieve a full clear.

## Method

- **Algorithm:** Maskable PPO
- **Observation:** 10 × 10 × 17 one-hot encoded tensor
- **Action Space:** 8,415 possible rectangular regions
- **Action Masking:** Restricts selection to valid, non-redundant actions.
- **Reward:** +1 per removed apple and +30 for a full clear.
- **Map Generation:** Procedurally generates new solvable maps for each episode.

## Network Architecture

Three main architectures were investigated:

1. **MLP:** Baseline fully connected actor-critic network.
2. **CNN + FC:** Convolutional feature extraction with a fully connected action head.
3. **CNN + Shared Action Scorer (SAS):** Evaluates candidate actions using a shared scoring network with spatial and action-specific features.

The final architecture consists of:

- CNN backbone for spatial feature extraction.
- Global, regional, and neighboring feature representations.
- Explicit geometric features for each candidate action.
- Shared action scorer for reusable action evaluation.
- Critic network for state-value estimation.

## Experimental Results

| Exp | Training Maps | Steps | Bonus | Architecture | Mean Score | Clear Rate |
|---|---|---:|---:|---|---:|---:|
| 1 | Single | 200k | 0 | MLP | 159.03 | 3% |
| 2 | Normal 100 | 200k | 0 | MLP | 160.65 | 7% |
| 3 | Hard 100 | 200k | 0 | MLP | 160.46 | 5% |
| 2-A | Normal 100 | 400k | 0 | MLP | 160.46 | 8% |
| 3-A | Hard 100 | 400k | 0 | MLP | 160.86 | 7% |
| 2-B | Normal 100 | 400k | +30 | MLP | 161.12 | 8% |
| 3-B | Hard 100 | 400k | +30 | MLP | 159.84 | 3% |
| 4 | Procedural | 200k | +30 | MLP | 159.49 | 3% |
| 5 | Procedural | 200k | +30 | CNN + FC | 160.98 | 11% |
| 6 | Procedural | 200k | +30 | CNN + SAS | 166.50 | 51% |
| **6-A** | **Procedural** | **400k** | **+30** | **CNN + SAS** | **168.46** | **77%** |

Evaluation: 10 held-out maps × 10 stochastic episodes.

The clear bonus was applied only during the additional 200k steps in Exp 2-B and Exp 3-B.

The results suggest that spatial representation and shared action evaluation are more effective than simply increasing training duration or map difficulty under the tested configurations.

## Installation

Python 3.11 is recommended.

```bash
python -m venv .venv
```

Activate the virtual environment:

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Manual Play

```bash
python play.py
```

### Train the CNN + SAS Agent

```bash
python train_spatial.py --arch shared --bonus 30 --timesteps 200000 --out models/exp7
```

### Evaluate

```bash
python evaluate.py --model models/exp6_A/latest.zip --map maps/test_101.json --episodes 10 --stochastic
```

### Visualize the Trained Agent

```bash
python play.py --mode model --model models/exp6_A/latest.zip --map maps/test_101.json --delay 250
```

## Project Structure

```text
apple_rl/
├── maps/                   # Training and evaluation maps
├── models/                 # Model checkpoints
├── logs/                   # Experimental results
├── tests/                  # Unit tests
├── game.py                 # Core game logic
├── env.py                  # Gymnasium environment
├── generate_map.py         # Solvable map generation
├── solver.py               # Random, Greedy, and DFS baselines
├── verify.py               # Map and solution verification
├── apple_policies.py       # CNN and shared action scorer
├── train.py                # Single-map training
├── train_multi.py          # Multi-map training
├── experiment3.py          # Hard-map selection and training
├── train_bonus.py          # Reward shaping experiments
├── train_procedural.py     # Procedural map training
├── train_spatial.py        # CNN and SAS training
├── evaluate.py             # Policy evaluation
├── play.py                 # Game visualization
└── requirements.txt
```
