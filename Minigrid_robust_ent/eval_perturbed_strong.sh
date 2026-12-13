#!/usr/bin/env bash
set -euo pipefail

# Evaluate checkpoints on selectable stronger perturbation modes.
#
# Available modes:
#   wall_random          5-cell wall connected to the outer wall (36 layouts, uniform)
#   random_blocks_10     dense random blocks, 10 cells
#   random_blocks_15     dense random blocks, 15 cells
#   random_blocks_20     dense random blocks, 20 cells
#   reward_corners       goal in a non-training corner
#   rooms                2x2 rooms connected by gaps
#   maze_small           small 1-cell-corridor maze
#
# The original modes and eval_perturbed.sh are unchanged.
#
# Usage:
#   bash eval_perturbed_strong.sh --all  # All 11 modes, 100 episodes per worker, no-decay checkpoints
#   bash eval_perturbed_strong.sh [CHECKPOINT_ROOT] [EPISODES_PER_WORKER] [MODES]
#
# MODES is a comma-separated list and overrides EVAL_MODES.
#
# Defaults:
#   CHECKPOINT_ROOT     = rl-starter-files/rl-starter-files/scripts/utils/STORAGE_20261123_030107_e3e130c7
#   EPISODES_PER_WORKER = 5
#   MODES               = wall_random,random_blocks_10,random_blocks_15,
#                         random_blocks_20,reward_corners
#
# Environment overrides:
#   EVAL_MODES           comma-separated mode list, e.g. "rooms,maze_small"
#   EVAL_RUN_TAG         run-name tag (default: strong)
#   EVAL_RL_STORAGE      where logs and checkpoint symlinks are written
#                        (default: rl-starter-files/rl-starter-files/scripts/
#                        utils/STORAGE_EVAL_STRONG_<timestamp>_<id>, new on every run)
#   EVAL_WANDB_PROJECT   W&B project (default: RobustEnt_Minigrid_PerturbEval_Strong_<timestamp>_<id>,
#                        new on every run)
#   EVAL_WANDB_MODE      online | offline | disabled (default: online)
#   EVAL_CONDA_ENV       conda environment (default: state_entropy_robust_rl)
#   EVAL_PROCS           number of parallel environments per run (default: 8)
#   EVAL_SKIP_EXISTING   with EVAL_RL_STORAGE and EVAL_WANDB_PROJECT set to an
#                        earlier run's values, set to 1 to skip checkpoints whose log already has all
#                        selected eval lines (default: 0)
#
# This launches train.py with --resume --frames 0, so no training happens: it
# loads each checkpoint, runs the selected perturbations, and writes to W&B.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${1:-}" == "--all" ]]; then
    if (( $# != 1 )); then
        echo "Usage: bash eval_perturbed_strong.sh --all" >&2
        exit 1
    fi
    set -- "" 100 "wall,elbow,random_blocks,reward_shift,wall_random,random_blocks_10,random_blocks_15,random_blocks_20,reward_corners,rooms,maze_small"
    EVAL_RUN_TAG="${EVAL_RUN_TAG:-all_no_decay}"
fi

CHECKPOINT_ROOT="${1:-$SCRIPT_DIR/rl-starter-files/rl-starter-files/scripts/utils/STORAGE_20261123_030107_e3e130c7}"
EPISODES="${2:-5}"

DEFAULT_EVAL_MODES="wall_random,random_blocks_10,random_blocks_15,random_blocks_20,reward_corners"
EVAL_MODES="${3:-${EVAL_MODES:-$DEFAULT_EVAL_MODES}}"
EVAL_LABELS=()
for mode in ${EVAL_MODES//,/ }; do
    if [[ -n "$mode" ]]; then
        EVAL_LABELS+=("$mode")
    fi
done
if (( ${#EVAL_LABELS[@]} == 0 )); then
    echo "No evaluation modes selected." >&2
    exit 1
fi
EVAL_MODES="$(IFS=','; printf '%s' "${EVAL_LABELS[*]}")"
RUN_TAG="${EVAL_RUN_TAG:-strong}"
RUN_TAG="$(printf '%s' "$RUN_TAG" | tr -c 'A-Za-z0-9_-' '_')"

if [[ ! -d "$CHECKPOINT_ROOT" ]]; then
    echo "Checkpoint root not found: $CHECKPOINT_ROOT" >&2
    exit 1
fi
CHECKPOINT_ROOT="$(cd "$CHECKPOINT_ROOT" && pwd)"

# A fresh ID per invocation, in the same format train.py uses for training
# runs: <timestamp>_<8 hex chars>. It names both the storage folder and the
# W&B project, so every rerun lands in a new folder and a new project.
EXPERIMENT_ID="$(date +%Y%m%d_%H%M%S)_$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')"

EVAL_STORAGE="${EVAL_RL_STORAGE:-$SCRIPT_DIR/rl-starter-files/rl-starter-files/scripts/utils/STORAGE_EVAL_STRONG_$EXPERIMENT_ID}"
mkdir -p "$EVAL_STORAGE"
EVAL_STORAGE="$(cd "$EVAL_STORAGE" && pwd)"

if [[ "${CONDA_DEFAULT_ENV:-}" != "${EVAL_CONDA_ENV:-state_entropy_robust_rl}" ]]; then
    if command -v conda >/dev/null 2>&1; then
        eval "$(conda shell.bash hook)"
        conda activate "${EVAL_CONDA_ENV:-state_entropy_robust_rl}"
    else
        echo "conda not found; activate '${EVAL_CONDA_ENV:-state_entropy_robust_rl}' manually." >&2
    fi
fi

export RL_STORAGE="$EVAL_STORAGE"
export WANDB_PROJECT="${EVAL_WANDB_PROJECT:-RobustEnt_Minigrid_PerturbEval_Strong_$EXPERIMENT_ID}"
export WANDB_MODE="${EVAL_WANDB_MODE:-online}"
export PYTHONPATH="$SCRIPT_DIR/torch-ac"

cd "$SCRIPT_DIR"

shopt -s nullglob
CHECKPOINTS=("$CHECKPOINT_ROOT"/*/status.pt)
if (( ${#CHECKPOINTS[@]} == 0 )); then
    echo "No checkpoints found under: $CHECKPOINT_ROOT/*/status.pt" >&2
    exit 1
fi

TOTAL=${#CHECKPOINTS[@]}
echo "Checkpoint root: $CHECKPOINT_ROOT"
echo "Found:           $TOTAL checkpoints"
echo "Eval logs:       $EVAL_STORAGE"
echo "W&B:             $WANDB_PROJECT (mode=$WANDB_MODE)"
echo "Run tag:         $RUN_TAG"
echo "Modes:           $EVAL_MODES"
echo "Episodes:        $EPISODES per worker with ${EVAL_PROCS:-8} workers"
echo

FAILED=()
INDEX=0

for CHECKPOINT in "${CHECKPOINTS[@]}"; do
    INDEX=$((INDEX + 1))
    CHECKPOINT="$(realpath "$CHECKPOINT")"
    CHECKPOINT_DIR="$(dirname "$CHECKPOINT")"
    CHECKPOINT_NAME="$(basename "$CHECKPOINT_DIR")"

    RUN_NAME="eval_${RUN_TAG}_${CHECKPOINT_NAME}_ep${EPISODES}"
    RUN_NAME="$(printf '%s' "$RUN_NAME" | tr -c 'A-Za-z0-9_-' '_')"
    MODEL_DIR="$EVAL_STORAGE/$RUN_NAME"

    if [[ "${EVAL_SKIP_EXISTING:-0}" == "1" && -f "$MODEL_DIR/log.txt" ]]; then
        ALL_DONE=1
        for label in "${EVAL_LABELS[@]}"; do
            if ! grep -qs "^Eval ${label} " "$MODEL_DIR/log.txt"; then
                ALL_DONE=0
                break
            fi
        done
        if [[ "$ALL_DONE" == "1" ]]; then
            echo "[$INDEX/$TOTAL] skip (already evaluated): $CHECKPOINT_NAME"
            continue
        fi
    fi

    # Parse beta, alpha and seed from names like
    # MiniGrid-EmptyEnv-v0_seed1_beta_0.07alpha_0.01
    BETA="0.0"
    ALPHA="0.0"
    SEED="1"
    if [[ "$CHECKPOINT_NAME" =~ _beta_([^a]+)alpha_(.+)$ ]]; then
        BETA="${BASH_REMATCH[1]}"
        ALPHA="${BASH_REMATCH[2]}"
    fi
    if [[ "$CHECKPOINT_NAME" =~ _seed([0-9]+)_ ]]; then
        SEED="${BASH_REMATCH[1]}"
    fi

    mkdir -p "$MODEL_DIR"
    # Relative link, so it still resolves after a git clone elsewhere.
    ln -sfn "$(realpath --relative-to="$MODEL_DIR" "$CHECKPOINT")" "$MODEL_DIR/status.pt"

    if [[ -f "$MODEL_DIR/experiment.json" ]]; then
        echo "  note: reusing existing eval directory; use a new EVAL_RL_STORAGE to reset." >&2
    fi

    echo "[$INDEX/$TOTAL] $CHECKPOINT_NAME | beta=$BETA alpha=$ALPHA seed=$SEED"

    if python3 rl-starter-files/rl-starter-files/scripts/train.py \
        --algo a2c \
        --env MiniGrid-EmptyEnv-v0 \
        --model "$RUN_NAME" \
        --resume \
        --frames 0 \
        --episodes "$EPISODES" \
        --procs "${EVAL_PROCS:-8}" \
        --seed "$SEED" \
        --beta "$BETA" \
        --entropy-coef "$ALPHA" \
        --eval-modes "$EVAL_MODES"; then
        echo "  done: $RUN_NAME"
    else
        echo "  FAILED: $RUN_NAME" >&2
        FAILED+=("$CHECKPOINT_NAME")
    fi
    echo
done

if (( ${#FAILED[@]} > 0 )); then
    echo "Failed checkpoints (${#FAILED[@]}):" >&2
    printf '  %s\n' "${FAILED[@]}" >&2
    exit 1
fi

echo "All ${TOTAL} checkpoints evaluated on the selected perturbations."
