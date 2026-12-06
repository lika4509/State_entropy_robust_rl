# State Entropy Regularization for Robust RL

Official implementation of *State Entropy Regularization for Robust RL* (NeurIPS 2025, Oral).

## Setup

A single conda environment covers both experiment directories. Create it from the repository root:

```bash
conda env create -f environment.yml
conda activate state_entropy_robust_rl
```

Or let `setup_env.sh` do all of it on a new machine: it installs Miniforge if no conda is found, clears `PYTHONPATH`, creates the env (or updates it if it exists; `SETUP_RECREATE=1` rebuilds it) and checks that the main packages import:

```bash
bash setup_env.sh
```

This installs Python 3.9, PyTorch (CUDA 12.x), legacy `gym` (for Minigrid), modern `gymnasium`+`mujoco` (for MuJoCo), and all shared tooling. `torch-ac` is installed in editable mode from `Minigrid_robust_ent/torch-ac`.

## Structure

- [`Minigrid_robust_ent/`](Minigrid_robust_ent/) — grid-world experiments; see its README for commands and output locations.
- [`Mujoco_robust_ent/`](Mujoco_robust_ent/) — continuous-control (Pusher/Ant) experiments; see its README.

`environment.yml` at this root installs both.

## Weight & Biases

Both projects log to W&B by default. Run `wandb login` once (or set `WANDB_API_KEY`) before training. MiniGrid creates a unique project per experiment unless `WANDB_PROJECT` specifies one; MuJoCo uses `RobustEnt_Mujoco`. MiniGrid checkpoint locations and resume options are described in its README. To disable tracking, use `WANDB_MODE=disabled` for MiniGrid / omit `--track` for MuJoCo.

## On shared / remote servers

If `conda env create` or `pip` fails with `dataclass() got an unexpected keyword argument 'slots'`, a pre-existing `PYTHONPATH` is shadowing the env's interpreter with a Python 3.13 one. Clear it first:

```bash
unset PYTHONPATH
conda env create -f environment.yml
```

The scripts re-set their own `PYTHONPATH` where needed, so this is a one-time shell fix.
