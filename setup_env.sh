#!/usr/bin/env bash
set -euo pipefail

# One-shot setup: install conda if it is missing, clear PYTHONPATH, create (or
# update) the state_entropy_robust_rl env from environment.yml, and check that
# the main packages import.
#
# Usage (from anywhere):
#   bash setup_env.sh
#
# Environment overrides:
#   SETUP_CONDA_DIR    where to install Miniforge if no conda is found
#                      (default: $HOME/miniforge3)
#   SETUP_RECREATE     set to 1 to delete and rebuild the env if it exists
#                      (default: 0, which updates the existing env instead)
#   SETUP_CONDA_INIT   set to 0 to skip `conda init bash` after a fresh
#                      Miniforge install (default: 1)
#
# Afterwards, in a new shell:
#   conda activate state_entropy_robust_rl

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/environment.yml"
ENV_NAME="$(sed -n 's/^name:[[:space:]]*//p' "$ENV_FILE" | head -n1)"
CONDA_DIR="${SETUP_CONDA_DIR:-$HOME/miniforge3}"

if [[ -z "$ENV_NAME" ]]; then
    echo "Could not read the env name from $ENV_FILE" >&2
    exit 1
fi

# A global PYTHONPATH (often pointing at a system Python 3.13) shadows the env's
# own packages and breaks conda/pip with errors such as
# "dataclass() got an unexpected keyword argument 'slots'".
if [[ -n "${PYTHONPATH:-}" ]]; then
    echo "Unsetting PYTHONPATH (was: $PYTHONPATH)"
fi
unset PYTHONPATH PYTHONHOME

# ---------------------------------------------------------------------------
# 1. Find conda, or install Miniforge
# ---------------------------------------------------------------------------
find_conda() {
    if command -v conda >/dev/null 2>&1; then
        CONDA_BASE="$(conda info --base)"
        return 0
    fi
    local candidate
    for candidate in "$CONDA_DIR" "$HOME/miniforge3" "$HOME/miniconda3" \
                     "$HOME/anaconda3" "$HOME/mambaforge" "/opt/conda"; do
        if [[ -x "$candidate/bin/conda" ]]; then
            CONDA_BASE="$candidate"
            return 0
        fi
    done
    return 1
}

download() {
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL "$1" -o "$2"
    elif command -v wget >/dev/null 2>&1; then
        wget -q "$1" -O "$2"
    else
        echo "Neither curl nor wget is available to download Miniforge." >&2
        exit 1
    fi
}

install_miniforge() {
    local os arch
    case "$(uname -s)" in
        Linux)  os="Linux" ;;
        Darwin) os="MacOSX" ;;
        *) echo "Unsupported OS: $(uname -s)" >&2; exit 1 ;;
    esac
    arch="$(uname -m)"
    if [[ "$os" == "MacOSX" && "$arch" == "aarch64" ]]; then
        arch="arm64"
    fi

    # Checksum files are only published under the versioned installer name, so
    # resolve the latest release tag first (GitHub redirects .../latest to
    # .../tag/<version>).
    local releases="https://github.com/conda-forge/miniforge/releases"
    local tag
    if command -v curl >/dev/null 2>&1; then
        tag="$(curl -fsSIL -o /dev/null -w '%{url_effective}' "$releases/latest")"
    else
        tag="$(wget -q --max-redirect=0 --server-response "$releases/latest" 2>&1 \
               | awk 'tolower($1) == "location:" {print $2}' | tail -n1)"
    fi
    tag="${tag##*/}"
    tag="${tag//$'\r'/}"
    if [[ -z "$tag" || "$tag" == "latest" ]]; then
        echo "Could not determine the latest Miniforge release." >&2
        exit 1
    fi

    local installer="Miniforge3-${tag}-${os}-${arch}.sh"
    local url="$releases/download/${tag}/${installer}"
    local tmp
    tmp="$(mktemp -d)"

    echo "Downloading $installer ..."
    download "$url" "$tmp/$installer"
    download "$url.sha256" "$tmp/$installer.sha256"

    echo "Verifying checksum ..."
    local expected actual
    expected="$(awk '{print $1}' "$tmp/$installer.sha256")"
    if command -v sha256sum >/dev/null 2>&1; then
        actual="$(sha256sum "$tmp/$installer" | awk '{print $1}')"
    else
        actual="$(shasum -a 256 "$tmp/$installer" | awk '{print $1}')"
    fi
    if [[ "$expected" != "$actual" ]]; then
        echo "Checksum mismatch for $installer; aborting." >&2
        rm -rf "$tmp"
        exit 1
    fi

    echo "Installing Miniforge into $CONDA_DIR ..."
    bash "$tmp/$installer" -b -p "$CONDA_DIR"
    rm -rf "$tmp"
    CONDA_BASE="$CONDA_DIR"
    FRESH_INSTALL=1
}

FRESH_INSTALL=0
CONDA_BASE=""
if find_conda; then
    echo "Using conda at $CONDA_BASE"
else
    install_miniforge
fi

# Make `conda activate` usable inside this script. conda's shell scripts read
# unset variables, so relax `set -u` while they run.
set +u
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"
set -u

if [[ "$FRESH_INSTALL" == "1" && "${SETUP_CONDA_INIT:-1}" == "1" ]]; then
    conda init bash >/dev/null
    echo "Ran 'conda init bash' (~/.bashrc updated)."
fi

# ---------------------------------------------------------------------------
# 2. Create or update the env
# ---------------------------------------------------------------------------
# Run from the repo root: environment.yml installs torch-ac with a relative
# path (-e ./Minigrid_robust_ent/torch-ac).
cd "$SCRIPT_DIR"

env_exists() {
    conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"
}

if env_exists && [[ "${SETUP_RECREATE:-0}" == "1" ]]; then
    echo "Removing existing env '$ENV_NAME' ..."
    conda env remove -y -n "$ENV_NAME"
fi

if env_exists; then
    echo "Updating existing env '$ENV_NAME' from environment.yml ..."
    conda env update -n "$ENV_NAME" -f "$ENV_FILE" --prune
else
    echo "Creating env '$ENV_NAME' from environment.yml ..."
    conda env create -n "$ENV_NAME" -f "$ENV_FILE"
fi

# ---------------------------------------------------------------------------
# 3. Check the install
# ---------------------------------------------------------------------------
set +u
conda activate "$ENV_NAME"
set -u
echo
echo "Checking imports in '$ENV_NAME' ..."
python - <<'EOF'
import importlib

modules = ["numpy", "torch", "gym", "gym_minigrid", "minigrid", "torch_ac",
           "tensorboardX", "wandb", "gymnasium", "mujoco"]
failed = []
for name in modules:
    try:
        module = importlib.import_module(name)
        print(f"  ok   {name:<14} {getattr(module, '__version__', '')}")
    except Exception as exc:  # report every failure, not just the first
        failed.append(name)
        print(f"  FAIL {name:<14} {type(exc).__name__}: {exc}")

import torch
print(f"  CUDA available: {torch.cuda.is_available()}")
if failed:
    raise SystemExit(f"Failed imports: {', '.join(failed)}")
EOF

echo
echo "Done. In a new shell run:"
echo "  conda activate $ENV_NAME"
echo "Log in to W&B once with 'wandb login' (or set WANDB_API_KEY)."
if [[ -n "$(grep -s 'PYTHONPATH' "$HOME/.bashrc" | grep -v unset || true)" ]]; then
    echo "Note: ~/.bashrc sets PYTHONPATH. Run 'unset PYTHONPATH' before using the env,"
    echo "or add 'unset PYTHONPATH' at the end of ~/.bashrc."
fi
