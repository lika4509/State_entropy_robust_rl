#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# Pilot settings: historical beta labels for 4-32; extrapolated for 1-2.
# Previous experiment: share the released full-group starting temperature across every run.
# starting_beta=800.0
# Scale the starting temperature with each target beta.
save_dir="${SAVE_DIR:-$HOME/work/data/mj_results/rollout_groups_scaled_start}"
if [[ -n "${SEED:-}" ]]; then
  seeds=("$SEED")
else
  seeds=({1..5})
fi
total_timesteps="${TOTAL_TIMESTEPS:-5000000}"
eval_episodes="${EVAL_EPISODES:-200}"

train_and_evaluate() {
  local group="$1" beta="$2" start="$3" ent="$4"
  local name="CustomPusher-v1__${seed}__alpha_${ent}_beta_${beta}_starting_beta_${start}_entropy_rollouts_${group}"
  if [[ -e "$save_dir/$name" ]]; then
    echo "Run already exists: $save_dir/$name. Choose another SAVE_DIR or SEED." >&2
    return 1
  fi
  mkdir -p "$save_dir/$name"
  echo "Training seed=$seed, entropy_rollouts=$group, starting_beta=$start, beta=$beta, ent_coef=$ent"
  python3 -u lstm_continuous_action_ppo.py \
    --seed "$seed" --num_envs 32 --num_steps 100 \
    --entropy_rollouts "$group" \
    --starting_beta "$start" --beta "$beta" --ent_coef "$ent" \
    --total_timesteps "$total_timesteps" --save_dir "$save_dir" \
    > "$save_dir/$name/train.log" 2>&1
  python3 -u Eval_pusher_wall.py \
    --checkpoint_dir "$save_dir/$name" --eval_episodes "$eval_episodes" \
    --results_csv "$save_dir/results.csv" \
    > "$save_dir/$name/eval.log" 2>&1
}

for seed in "${seeds[@]}"; do
  for group in 1 2 4 8 16 32; do
    if [[ "${SKIP_UNCHANGED:-0}" == 1 && "$group" == 32 ]]; then continue; fi
    case "$group" in
      1)  beta=7.5 ;;
      2)  beta=15.0 ;;
      4)  beta=30.0 ;;
      8)  beta=60.0 ;;
      16) beta=100.0 ;;
      32) beta=160.0 ;;
    esac
    # starting_beta=800.0  # Previous experiment: same starting beta for all groups.
    starting_beta=$(python3 -c 'import sys; print(5 * float(sys.argv[1]))' "$beta")
    train_and_evaluate "$group" "$beta" "$starting_beta" 0.01
  done

  # Policy-only baseline: state-entropy reward is zero throughout.
  if [[ "${SKIP_UNCHANGED:-0}" != 1 ]]; then
    train_and_evaluate 32 0.0 0.0 0.02
  fi
done
