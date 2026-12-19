# Cross-Embodiment Vision-Language-Action Policy

A compact VLA that maps a camera image and a language instruction to an action chunk for **two simulated
robot arms with different action dimensions**, trained with **flow matching**, with an optional
**future-prediction head** (a world-model-style auxiliary objective).

Built to study one question: *what is the best way to train one policy across embodiments with
different action spaces, and does predicting the future help?*

![Expert demonstrations for both robots](assets/env_demo.png)

## Setup

| | Robot A | Robot B |
|---|---|---|
| Body | 2-joint planar arm + gripper | 4-joint planar arm + gripper (redundant) |
| Action | 3 (Δq1, Δq2, grip) | 5 (Δq1..Δq4, grip) |
| Proprioception | 5 (sin/cos q, grip) | 9 |
| Demos used | 400 episodes | 100 episodes (low-data robot) |

**Task:** *"put the {red/green/blue} block in the {left/middle/right} zone"* (three phrasings). Three blocks,
random positions; success = target block released inside the target zone within 120 steps.
**Observations:** 64×64 RGB render + proprioception + instruction.
**Demonstrations:** scripted expert (damped-least-squares IK) with DART-style noise injection; clean labels recorded.

## Model (~1.7M parameters)

- 8×8 patch embedding → 64 image tokens; word embeddings for the instruction; robot-embedding token; proprio token
- 4-layer transformer encoder (d=128)
- **Action expert:** 3-layer transformer decoder that cross-attends to the encoder context and predicts the
  flow-matching velocity for an action chunk of H=8 steps. `x_t = t·ε + (1−t)·a`, target `ε − a`, 10 Euler steps at inference.
- **Action heads:** `shared` = one projection over actions zero-padded to 5 dims, padded dims masked from loss;
  `specific` = per-robot state-in / action-in / action-out layers.
- **Future head (optional):** decodes the image tokens into the 16×16 frame H steps ahead (MSE, weight 0.5).

## Experiments

| config | what it tests |
|---|---|
| `sep_A`, `sep_B` | separate models per robot (baseline) |
| `joint_shared` | one model, both robots, padded shared head |
| `joint_specific` | one model, robot-specific input/output layers |
| `joint_*_future` | + future-prediction objective |

Each run: 10k steps, batch 128 (balanced across robots), AdamW 3e-4, cosine schedule. Evaluation: 200 fixed
episodes per robot (same seeds for every run), closed-loop, executing 4 of 8 predicted actions before replanning.
Runs repeat over 3 seeds.

## Results

Experiments are in progress. Results will be added in a future update.

## Usage

```powershell
pip install torch numpy matplotlib
python -m vla.data                     # generate demos (~1 min) into %USERPROFILE%\vla_work\data
python -m vla.train --name joint_shared --robots A B --head shared --seed 0
python -m vla.sweep --seeds 0 1 2      # full grid, skips finished runs
python -m vla.summarize                # results table
```

Data, checkpoints and logs live in `%USERPROFILE%\vla_work` (override with `VLA_WORK`), outside the repo.
