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

Success rate over 200 fixed evaluation episodes per robot (closed-loop, simulation).

**Diagnosis (first version, 400 demos, 10k steps):** 5.5% success on robot A. Failure breakdown showed the arm
reached the target block in only 13% of episodes and grasped a wrong block in 13%. Fixes: gripper-recovery
demonstrations, FiLM language conditioning of image features, and an instruction-conditioned spatial-softmax keypoint token.

| Robot A, separate model | Demos | Steps | Success |
|---|---|---|---|
| scratch encoder (3 seeds) | 400 | 10k | 21.8% ± 1.2 |
| scratch encoder | 400 | 20k | 20.0% |
| scratch encoder | 1,600 | 20k | 26.5% |
| scratch encoder (2 seeds) | 1,600 | 15k | 25.5%, 26.5% |
| **pretrained ResNet-18 encoder** (1 seed) | 1,600 | 15k | **35.5%** |

| Robot B, separate model, scratch encoder | Demos | Steps | Success |
|---|---|---|---|
| 3 seeds | 100 | 10k | 11.0% ± 1.2 |
| 2 seeds | 400 | 15k | 22.5%, 17.5% |

**Cross-embodiment comparison** (pretrained ResNet-18 encoder, robot A 1,600 demos, robot B 400 demos, 15k steps,
1 seed, 200 episodes per robot; differences of a few points are within noise, about ±3 points):

| Setup | Robot A | Robot B |
|---|---|---|
| separate model per robot | 35.5% | 28.0% |
| joint, shared action head | 33.5% | 32.0% |
| joint, robot-specific heads | 36.0% | 28.0% |
| joint, shared head + future-frame prediction | 36.0% | **36.5%** |
| joint, robot-specific heads + future-frame prediction | 34.0% | 34.0% |

In this single-seed run, the low-data robot B scored highest with joint training plus the future-prediction
objective (36.5% vs 28.0% separately); more seeds are needed to confirm it.

Related work this is a small-scale study of: Octo, CrossFormer and HPT (cross-embodiment policies); π0 and SmolVLA
(flow-matching VLAs); GR-1 and UniPi (future prediction for control).

## Usage

```powershell
pip install torch numpy matplotlib
python -m vla.data                     # generate demos (~1 min) into %USERPROFILE%\vla_work\data
python -m vla.train --name joint_shared --robots A B --head shared --seed 0
python -m vla.sweep --seeds 0 1 2      # full grid, skips finished runs
python -m vla.summarize                # results table
```

Data, checkpoints and logs live in `%USERPROFILE%\vla_work` (override with `VLA_WORK`), outside the repo.
