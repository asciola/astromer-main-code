#!/bin/bash
# Pretrain one model on the cluster. Every setting below has a default and can be
# overridden at submit time, so one file covers every window size, base vs MHLA,
# and the synthetic or ZTF data. Submit from the repo root:
#
#   base models at five window sizes
#     for W in 200 400 600 800 1000; do WINDOW_SIZE=$W sbatch -J synth_base_$W run_pretrain.sh; done
#   MHLA (latent 16) at two
#     for W in 200 800; do WINDOW_SIZE=$W LATENT=16 sbatch -J synth_mhla_$W run_pretrain.sh; done
#   ZTF instead of the synthetic set
#     DATA=<records root> PREFIX=ztfsurvivors_full WINDOW_SIZE=400 sbatch run_pretrain.sh
#
# Set variables inline as above, not with `export`: an exported value stays in your
# shell and silently applies to every later sbatch. The "Experiment:" line at the
# top of each job's output says what actually ran. DRY_RUN=1 bash run_pretrain.sh
# prints the command without loading anything or training.
#
#   WINDOW_SIZE  points per window                     (default 1000)
#   LATENT       empty = base model; a number = MHLA   (default empty)
#                with that latent size (--use-kv-cache --latent-dim)
#   DATA         records root holding train/ and validation/ (NOT its fold_0/)
#   PREFIX       start of the experiment name          (default synthtau_full)
#   NUM_LAYERS, LR, BS, DROPOUT                         (defaults 6, 5e-5, 256, 0.1)
#   EXTRA        any further pretrain.py flags, e.g. EXTRA="--sampling"
#
# The experiment name ends the way plot_window_trend.py and length_mass_gain.py
# parse it: ..._base_<bs>_<window>_K_baseline or ..._K_01_<latent>_<window>.
#
# The -o / -e directories must exist before submitting (sbatch cannot create them):
#   mkdir -p outputs errors
#SBATCH -p seas_gpu
##SBATCH -p gpu_requeue
#SBATCH --ntasks=1
#SBATCH -c 3
#SBATCH --gres=gpu:nvidia_h200:1
##SBATCH --gres=gpu:1
#SBATCH -o ./outputs/output_%j.txt
#SBATCH -e ./errors/errors_%j.txt
#SBATCH -t 2-00:00
##SBATCH -t 1:00:00
#SBATCH --mem=100GB

NUM_LAYERS=${NUM_LAYERS:-6}
LR=${LR:-5e-5}
BS=${BS:-256}
WINDOW_SIZE=${WINDOW_SIZE:-1000}
DROPOUT=${DROPOUT:-0.1}
LATENT=${LATENT:-}
DATA=${DATA:-/n/holylabs/protopapas_lab/Lab/asciola/data/synth_tau/}
PREFIX=${PREFIX:-synthtau_full}

if [[ -n "$LATENT" ]]; then
    EXP=${PREFIX}_${DROPOUT}_${NUM_LAYERS}_${LR}_${BS}_K_01_${LATENT}_${WINDOW_SIZE}
    MHLA=(--use-kv-cache --latent-dim "$LATENT")
else
    EXP=${PREFIX}_${DROPOUT}_${NUM_LAYERS}_${LR}_base_${BS}_${WINDOW_SIZE}_K_baseline
    MHLA=()
fi

# shellcheck disable=SC2206  # EXTRA is split into flags on purpose
CMD=(python -m presentation.pipelines.pipeline_0.pretrain
     --exp-name "$EXP"
     --data "$DATA"
     --gpu 0
     --lr "$LR"
     --bs "$BS"
     --num-layers "$NUM_LAYERS"
     --rs 0.1
     --same 0.1
     --mask-format K
     --dropout "$DROPOUT"
     --num_epochs 100
     --window-size "$WINDOW_SIZE"
     "${MHLA[@]}"
     ${EXTRA:-})

echo "Experiment: $EXP"
if [[ -n "${DRY_RUN:-}" ]]; then
    echo "${CMD[*]}"
    exit 0
fi

# Clean out any old modules
module purge

# Activate the uv-managed environment (see pyproject.toml). It also puts the
# venv's CUDA libraries on LD_LIBRARY_PATH, without which TF cannot use the GPU.
source /n/home07/asciola/astromer-main-code/activate_env.sh

echo "Using python: $(which python)"
export PYTHONUNBUFFERED=1

srun -n 1 --gres=gpu:1 /usr/bin/time -v "${CMD[@]}"
