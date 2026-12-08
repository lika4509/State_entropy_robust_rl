# Continuous-Control State-Entropy Regularization for Robust RL

This directory builds on the PPO implementation from **CleanRL**: https://github.com/vwxyzjn/cleanrl.

---

## Requirements

The single `environment.yml` at the **repository root** covers these experiments too. Run it from the repo root:

```bash
cd ..                                  # repo root: State_entropy_robust_rl/
conda env create -f environment.yml
conda activate state_entropy_robust_rl
```

This brings in `gymnasium==0.28.1`, `mujoco==2.3.3`, `cffi`, `imageio`, `tyro`, `tensorboard`, and `torch==2.5.1`. `mujoco` needs `cffi` and `imageio` at runtime — they are already in the env file. If you see `No module named '_cffi_backend'` or `No module named 'imageio'`, rerun the env creation/update.

## Training

`lstm_continuous_action_ppo.py` runs PPO with a state-entropy intrinsic reward. Key flags:

- **`--ent_coef`** – policy-entropy coefficient.
- **`--starting_beta`** – initial state-entropy coefficient.
- **`--beta`** – final state-entropy coefficient (where `starting_beta` decays to).
- **`--beta_discount`** – discount factor for the state-entropy intrinsic reward.
- **`--ent_coef_decay`** – linearly anneal `ent_coef` to 0 over training (boolean).
- **`--num_envs`** – parallel environments; sets rollouts per PPO update and batch size for state-entropy estimation.
- **`--num_steps`** – steps per rollout; batch size = `num_envs × num_steps`.
- **`--save_dir`** – where the model and TensorBoard events are written.
- **`--track`** – log to Weight & Biases. Enabled in `train_and_evaluate.sh`, so it requires `wandb login` or `WANDB_API_KEY`.
- **`--wandb_project_name`** / **`--wandb_entity`** – wandb destination. The script sets the project to `RobustEnt_Mujoco`; entity defaults to your own account.

## Training + evaluation (the "wall" experiment)

```bash
wandb login

cd Mujoco_robust_ent
bash train_and_evaluate.sh
```

Models, TensorBoard events, and the eval CSV all land under the `save_dir` set at the top of the script (currently `$HOME/data/mj_results/pusher_puck/`). To skip wandb, remove `--track True` from the script and pass nothing — `--track` defaults to `False`.

## Rollout-group experiment

`--entropy_rollouts` controls how many rollout sequences share an entropy
estimate; it must divide `--num_envs`. The sweep uses groups 1, 2, 4, 8, 16, 32
while keeping PPO's batch fixed at 32 x 100 transitions.

Target betas are 7.5, 15, 30, 60, 100, 160 respectively; starting beta is five
times each target (37.5, 75, 150, 300, 500, 800).
Values for groups 4-32 come from unverified historical labels; 1-2 are
extrapolated. The starting-temperature ratio is our assumption. The policy-entropy
regularization coefficient is 0.01 for mixed runs and 0.02 for the policy-only
baseline, matching the original MuJoCo evaluation configs. Both betas are zero
for the policy-only baseline.

```bash
cd Mujoco_robust_ent
bash train_rollout_groups.sh
# Follow-up: reuse previous group-32 and policy-only results (25 new runs).
SKIP_UNCHANGED=1 bash train_rollout_groups.sh
# Short execution check:
SEED=1 TOTAL_TIMESTEPS=3200 EVAL_EPISODES=2 SAVE_DIR=runs_group_smoke bash train_rollout_groups.sh
```

Defaults: seeds 1-5 (35 training runs), five million steps per policy, and
200 evaluation episodes each in nominal and obstacle Pusher. Runs are sequential;
W&B is off. Set `SEED=1` for one seed. `TOTAL_TIMESTEPS`, `EVAL_EPISODES`, and
`SAVE_DIR` override the other settings.
`SKIP_UNCHANGED=1` skips group 32 and policy-only; their previous CSV results
remain in the original experiment and are not copied into the new output.

Outputs default to `$HOME/work/data/mj_results/rollout_groups_scaled_start`: separate checkpoint
folders (weights, normalization statistics, TensorBoard events, `evaluation.csv`,
`train.log`, `eval.log`), and combined `results.csv`. Existing run folders
are rejected; checkpoints are saved only at training completion.

Re-evaluate one checkpoint:

```bash
python Eval_pusher_wall.py --checkpoint_dir /path/to/run_directory \
  --eval_episodes 200 --results_csv /path/to/results.csv
```

Re-evaluation replaces its CSV rows; use one writer at a time. This mode preserves
per-coordinate normalization and clips observations, correcting the legacy
evaluator's scalar normalization. Tests: `python test_entropy_groups.py -v`.

## Where outputs land

```
$save_dir/
├── CustomPusher-v1__<seed>__alpha_.../    # model + TensorBoard events
└── pusher_wall_alpha.csv                   # eval results (pinned to --load_dir)
```

`Eval_pusher_wall.py` writes its CSV **into the same `--load_dir` you read the model from**, not the current working directory. The other eval scripts (`Eval_pusher_reward_shift.py`, `Eval_Ant_hurdels.py`) follow the same pattern.

## Remote / shared servers (Renku)

Same caveat as the Minigrid README: a tainted global `PYTHONPATH` shadows the env's interpreter and produces the `dataclass() got an unexpected keyword argument 'slots'` install error. Clear it first:

```bash
unset PYTHONPATH
conda env create -f environment.yml
```

For TensorBoard on these scripts, `tensorboard --logdir $HOME/data/mj_results/pusher_puck --port 6006 &`.
