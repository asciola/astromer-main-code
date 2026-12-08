#!/usr/bin/env bash
# Activate a uv-managed environment for this repo. This replaces the old
#     source ~/anaconda3/etc/profile.d/conda.sh
#     conda activate astromer
# two-liner. It must be SOURCED, not executed:
#
#     source /n/home07/asciola/astromer-main-code/activate_env.sh        # TF env
#     source /n/home07/asciola/astromer-main-code/activate_env.sh agn    # GPU torch env
#
#   tf  (default) -> .venv               pretraining, finetuning, embeddings,
#                                        record conversion, plotting
#   agn           -> envs/agn-torch/.venv  fit_regressor.py --model mlp (GPU)
#
# Create or update either with, from the repo root:
#     uv sync                           # tf
#     uv sync --project envs/agn-torch  # agn

_ae_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# On the FASRC cluster, uv's cache and its downloaded interpreters live on lab
# storage: /n/home07 is at its quota, and both are large and freely
# regenerable. Only do this where that storage actually exists, so the script
# still works on a laptop. Values already set in the environment win.
_ae_lab="/n/holylabs/protopapas_lab/Lab/asciola"
if [ -d "$_ae_lab" ]; then
    export UV_CACHE_DIR="${UV_CACHE_DIR:-$_ae_lab/uv-cache}"
    export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$_ae_lab/uv-python}"
fi
unset _ae_lab
case ":$PATH:" in
    *":$HOME/.local/bin:"*) ;;
    *) export PATH="$HOME/.local/bin:$PATH" ;;
esac

case "${1:-tf}" in
    tf|astromer)        _ae_venv="$_ae_root/.venv" ;         _ae_sync="uv sync" ;;
    agn|torch|agn-torch) _ae_venv="$_ae_root/envs/agn-torch/.venv"; _ae_sync="uv sync --project envs/agn-torch" ;;
    *)
        echo "activate_env.sh: unknown environment '$1' (expected 'tf' or 'agn')" >&2
        return 1 2>/dev/null || exit 1
        ;;
esac

if [ ! -f "$_ae_venv/bin/activate" ]; then
    echo "activate_env.sh: no environment at $_ae_venv" >&2
    echo "  create it from the repo root with:  $_ae_sync" >&2
    unset _ae_root _ae_venv _ae_sync
    return 1 2>/dev/null || exit 1
fi

# shellcheck disable=SC1091
. "$_ae_venv/bin/activate"

# Put the pip-installed CUDA libraries (site-packages/nvidia/*/lib, from
# tensorflow[and-cuda]) on LD_LIBRARY_PATH. TensorFlow 2.21 finds most of them on
# its own, but not libcusolver.so.11, and one missing library makes it skip the
# GPU entirely ("Cannot dlopen some GPU libraries") and train on the CPU. The
# loader reads LD_LIBRARY_PATH only when a process starts, so it has to be set
# here, not from Python. find rather than a glob: an unmatched glob is an error
# in zsh, and a venv without CUDA libraries (a Mac) simply adds nothing.
_ae_cuda="$(find "$_ae_venv/lib" -mindepth 5 -maxdepth 5 -type d \
    -path '*/site-packages/nvidia/*/lib' 2>/dev/null | sort | paste -sd: -)"
if [ -n "$_ae_cuda" ]; then
    case ":${LD_LIBRARY_PATH:-}:" in
        *":$_ae_cuda:"*) ;;                           # already there (sourced twice)
        *) export LD_LIBRARY_PATH="$_ae_cuda${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
    esac
fi
unset _ae_root _ae_venv _ae_sync _ae_cuda
