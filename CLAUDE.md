# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A fork of **Astromer 2** (self-supervised transformer for astronomical light curves, TensorFlow 2.14) that has been extended on the `acs-MHLA` branch with:

1. **Multi-Head Latent Attention (MHLA)**, an optional KV-compressed attention layer in the encoder.
2. An **AGN/quasar regression study**: pretrain on ZTF light curves (`ztfsurvivors`), freeze the encoder, extract pooled embeddings for a held-out quasar set, and regress redshift (`z`), black-hole mass (`m`, LOGMBH), and Eddington ratio (`e`) with ridge or MLP heads. Models are compared across window size and latent size.

There is no test suite, linter, or build step. Training and embedding extraction run on a SLURM GPU cluster (Harvard FASRC, `seas_gpu` partition). The regression and plotting scripts run locally on cached `.npz`/`.csv` outputs.

## Environments (uv, not conda)

Dependencies are managed by **uv**. There are two environments. Both now use CUDA 12 and numpy 2, so they could probably be merged, but that has not been tried.

| | project | venv | Python | for |
|---|---|---|---|---|
| **tf** (default) | `pyproject.toml` | `.venv` | 3.12 | pretraining, finetuning, embeddings, record conversion, plotting |
| **agn** | `envs/agn-torch/pyproject.toml` | `envs/agn-torch/.venv` | 3.11 | `fit_regressor.py --model mlp` on a GPU |

```bash
uv sync                           # create/update the tf env
uv sync --project envs/agn-torch  # create/update the agn env
```

In scripts, `source activate_env.sh` (optionally `source activate_env.sh agn`) replaces the old `conda activate` two-liner. Interactively, `uv run python ...` also works and syncs first.

**On a GPU node, use `activate_env.sh`, not bare `uv run`.** It also puts the venv's `site-packages/nvidia/*/lib` on `LD_LIBRARY_PATH`. TF 2.21 does not find `libcusolver.so.11` from its pip package on its own, and one missing CUDA library makes TF skip the GPU and train on the CPU ("Cannot dlopen some GPU libraries"). `pretrain.py` exits at startup when `--gpu` asks for a GPU that TF cannot see. To check a node, run `TF_CPP_MAX_VLOG_LEVEL=1 python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"`: any `dlerror` line names the missing library.

uv's cache and its downloaded interpreters are kept on lab storage (`UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`, set by `activate_env.sh`) because `/n/home07` sits at its quota. Both are large and freely regenerable; never put them back in `$HOME`.

**TensorFlow 2.21 / Keras 3.** The tf env is Python 3.12 with TF 2.21, where `tf.keras` is Keras 3 (TF 2.21 has wheels up to cp313). The GPU libraries come from the `tensorflow[and-cuda]` extra (CUDA 12, cuDNN 9; Linux only, so a Mac gets a CPU-only TF). The extra no longer pulls in `tensorrt`, which once pinned this project to Python 3.10. TF 2.21 also dropped its `tensorboard` dependency; it is listed explicitly for viewing logs (training writes them with `tf.summary`). Before commit e4c0bbc (November 2026), the env was Python 3.11 / TF 2.14 (Keras 2), and every checkpoint in `presentation/results` was written by it. Compatibility rules:
- **Old checkpoints** keep their Keras 2 HDF5 group names (`_layer_checkpoint_dependencies/...` where Keras 3 expects `layers/...`). Keras 3 maps that name for top-level layers only, so plain `model.load_weights` fails on the attention blocks. Always load through `load_weights_compat()` in `presentation/pipelines/steps/model_design.py` (`load_pt_model` and resume already do). It converts into a temporary copy and never touches the file. `check_checkpoints.py dump` (once per env) and `compare` verify that a list of checkpoints gives the same outputs in both envs.
- **Functional models.** Keras 3 refuses TF functions (`tf.reduce_sum`, `tf.stack`, ...) on the symbolic tensors of a functional model being built. Put those steps in a layer (`src/layers/pooling.py`: `MaskedMean`, `Stack`); arithmetic operators are fine. To use a pretrained encoder's per-layer outputs in a new functional model, use `EncoderByLayer(encoder)` (`src/layers/encoders.py`), not `encoder(x, z_by_layer=True)`. Keras 3 cannot connect a second call of a layer that returns a list after its first call returned one tensor.
- **Variables.** Create layer variables with `add_weight`. Keras 3 does not track a bare `tf.Variable` attribute, so it would be neither trained nor saved.
- **Weight files.** Keras 3 writes only `*.weights.h5`. The old TensorFlow-checkpoint `weights` files (finetune/classify before this change) cannot be loaded by Keras 3.
- **Optimizer state.** `latest/optimizer_state.pkl` stores Adam's moments per trainable variable (`optimizer_state()` / `restore_optimizer_state()` in `src/training/utils.py`), because `optimizer.variables` differs between Keras 2 and 3. Resume still reads the old TF 2.14 format. If the state does not fit the model, it warns and continues with fresh moments rather than restoring wrong values.

Add a dependency with `uv add <pkg>` (the tf env) or `uv add --project envs/agn-torch <pkg>`, then commit the changed `uv.lock`. `mlflow` and Jupyter are optional extras (`uv sync --extra notebook`), not part of the default install.

## Running code

Run everything **from the repo root**. Imports are package-absolute (`from src...`, `from presentation.pipelines.steps...`), and `presentation/` has no `__init__.py`, so pipeline scripts only work as namespace-package modules:

```bash
# Pretrain (single GPU). The output goes to presentation/results/<exp-name>/<timestamp>/pretraining/
python -m presentation.pipelines.pipeline_0.pretrain --data <records_dir> --exp-name <name> --gpu 0 \
    --window-size 200 --num-layers 6 --num-heads 4 --head-dim 64 --mask-format K
# Add MHLA:   --use-kv-cache --latent-dim 16
# Resume:     --checkpoint <path/to/.../pretraining>

# Finetune / classify (original paper pipeline)
python -m presentation.pipelines.pipeline_0.finetune --pt-model <.../pretraining> --data <records_dir> --gpu 0

# Debug run (takes 2 batches and runs 2 epochs)
python -m presentation.pipelines.pipeline_0.pretrain --data <records_dir> --debug
```

On the cluster, submit pretraining with `run_pretrain.sh` (repo root). It takes its settings from the environment at submit time (`WINDOW_SIZE`, `LATENT` for MHLA, `DATA`, `PREFIX`, ...), builds an experiment name in the form the analysis scripts parse, and `DRY_RUN=1` prints the command instead. For example: `for W in 200 400 600 800 1000; do WINDOW_SIZE=$W sbatch -J base_$W run_pretrain.sh; done`.

`finetune.py` does not currently run: it imports `presentation.scripts.disttrain`, which lives at `presentation/scripts/distributed/disttrain.py` (true since the v2 import). Many bash files under `presentation/pipelines/*/bash/` and `presentation/tutorials/*.md` are stale. They call `presentation.scripts.pretrain` and `presentation.scripts.test_model`, which no longer exist. The current entry points are the ones listed above. Paths in the README that start with `context/presentation/...` actually mean `presentation/...`.

Datasets for the original paper (alcock, atlas, macho, ogle): `cd data && bash get_data.sh <name>[-record]`.

## AGN regression pipeline (top-level scripts)

Each script has a detailed docstring. Read it before changing the script. The data flow is:

1. `crossmatch_labels.py` builds `qzo_labels.csv`. It decodes RA/Dec from Pan-STARRS1 objIDs and crossmatches them to the Wu & Shen DR16Q catalog. `check_labels.py` validates the result.
2. `survivor_overlap.py detect|fetch|match` writes `pretrain_overlap.csv`, which flags quasars that were already in the ZTF pretraining set (queries IRSA TAP).
3. `agn_to_tfrecord.py` converts per-source CSVs into TFRecord shards. Each (source, band) pair becomes one light curve with `lcid = "<sourceid>_b<band>"`, and the script writes `lc_index.csv` (labels, flags, photometric stats).
4. `extract_embeddings.py` (run as `python -m extract_embeddings`; it needs TF) takes a frozen encoder and masked-mean pools it over time. Windows are averaged per `lcid`, and the result is written to `.npz` (`lcid`, `X`, `exp_name`, `window_size`, `pool`). On the cluster this runs as a SLURM array over `models.txt`: see `run_extract_array.sh`.
5. `fit_regressor.py` needs no TF (MLP uses torch). It averages or concatenates bands to one row per source and runs KFold out-of-fold predictions. It also fits a "summary statistics only" **control**, adds those stats to the embeddings with `--with-stats`, and runs a paired bootstrap against the control. It writes `summary.csv`, `predictions.csv`, and `bootstrap_vs_reference.csv` to `--out-dir`. To tune the MLP once, run `--tune`, then pass the resulting `mlp_config.json` to every run with `--mlp-config`.
6. Analysis of the outputs: `summarize_results.py` (tables, including LaTeX), `plot_window_trend.py`, `plot_true_vs_pred.py`, `length_mass_gain.py`, `oof_complementarity.py`.

Synthetic data for the window-length question (both write `train/`, `validation/` and a labelled `fold_0/test/` that the steps above consume):
- `synth_tau_records.py` is the current plan. It makes fully synthetic damped-random-walk curves (regular cadence) with the correlation length tau drawn directly. It is meant for pretraining short- and long-window models (base and MHLA) on it and regressing log tau with `fit_regressor.py --targets t` (column `LOGTAU`). Use `--amp-mode diffusion --err-min 0.002 --err-max 0.01`. The default `--amp-mode sf` (SF_inf drawn over only 10x, independent of tau) leaves tau readable from how fast a short window's random walk spreads. Models trained on it (the first `synthtau_full_*` runs) came within ~0.05 dex of what a 200- or 1000-point window allows, and the two windows allow almost the same. `diffusion` draws D = SF_inf^2 / tau independently of tau, which removes that route. In a model-free check, a 1000-point window then beats a 200-point one by 0.1-0.17 dex at some tau. Per-bin RMSE in the middle of the tau range flatters a model that cannot measure tau, since it predicts the middle, so also look at predicted vs true. `tau_by_bin.py` does this comparison from `predictions.csv`. It prints per-bin RMSE averaged over repeat runs (an `_r<N>_` tag in the experiment name, e.g. `PREFIX=synthtaudiff_r1_full` in `run_pretrain.sh`) with their spread, the short-minus-long window gap, and the mean prediction per bin. With `--records`/`--index` it also prints the model-free reference for each window.
- `synth_drw_records.py` is the earlier version: tau derived from a black-hole mass, real ZTF cadences, mass as the target.

`cluster_results/` holds the SLURM scripts (`run_ridge*.sh`, `run_agn_mlp.sh`) and outputs pulled back from the cluster. Cluster data lives under `/n/holylabs/protopapas_lab/Lab/asciola/`.

**Model naming is parsed by the downstream scripts**. Keep the experiment names in this form:
- MHLA: `..._K_01_<latent>_<window>`, for example `ztfsurvivors_full_6_5e-5_256_K_01_16_200`
- No bottleneck: `..._base_256_<window>_K_baseline`

The regexes are in `length_mass_gain.py` and `plot_window_trend.py`.

Things to know about the data:
- The loader zero-means each window, so the encoder never sees mean magnitude. That is why the photometric-stats control is strong and why `--with-stats` exists.
- `LOGMBH == 0` / err `-1` are catalog "not measured" sentinels.
- Read IDs as strings. 18-digit PS1 IDs do not survive a float64 round trip.

## Model architecture (big picture)

- `presentation/pipelines/steps/model_design.py`: `build_model(params)` chooses `arch='zero'` (`src/models/astromer_0.py`, the original Astromer 1) or `arch='base'` (`src/models/astromer_1.py`, Astromer 2). `load_pt_model(dir)` rebuilds the model from `<dir>/config.toml` (the saved argparse namespace) and loads `<dir>/out.weights.h5`. Any new model hyperparameter must be added to the pretrain argparse, read in `build_model` (with a default for old configs that lack the key), and passed through `get_ASTROMER` → `Encoder` → `AttentionBlock`.
- `src/layers/encoders.py` `Encoder`: a Dense input projection plus a time positional encoding (`PositionalEncoder2`), followed by N `AttentionBlock`s. Called with `z_by_layer=True`, it returns a list of per-layer outputs, which the classifiers and `--pool concat` use.
- `src/layers/attblock.py` `AttentionBlock`: Pre-LN. It uses `HeadAttentionMulti` (standard) by default. When `use_cache=True` it uses `SimpleHeadAttentionMultiLatent` (MHLA, `src/layers/attention.py`), which compresses x to a shared `c_kv` with `latent_dim` dimensions. K is `c_kv` itself, shared across heads. V is up-projected from `c_kv`. Q is projected to `latent_dim` per head. The flag `--use-kv-cache` is what turns on MHLA, and it requires `--latent-dim`. Under `training=True` the block bypasses the cache logic. The inference path keeps a recurrent KV cache, so call `encoder.reset_caches()` between batches.
- Masking: `mask_in` = 1 marks masked or padded steps. Attention adds `m_alpha * mask` to the logits (`mask_format` K/Q/QK). That hides masked steps only as keys: the loader leaves their true values in `input`, and a step's own value still reaches its output through the residual path, so masked inputs must be overwritten before the encoder. `AddMSKToken` does that (learned token, or fixed 0 with `--no-msk-token`) when the config has `apply_msk_token = true`, which `pretrain.py` writes by default. Until that key existed the layer was silently left out of the graph (it mutated the Input dict in place), so **every model trained before it saw the answer at masked steps**. `build_model` treats a missing key as false, which rebuilds those models exactly as trained so their checkpoints still load; `--legacy-mask` trains a new one the same way, for comparisons. Pretraining loss is masked RMSE over `mask_out` (`src/losses/rmse.py`), optionally error-weighted (`--correct-loss`).
- Mixed precision: `pretrain.py` sets the global `mixed_bfloat16` policy. Layers explicitly cast tensors to matching dtypes, and `CustomModel.call` casts outputs to float32. Keep those casts when you edit layers.

## Data loading

`src/data/loaders.py` `get_loader` accepts:
- a directory of TFRecord `.record` shards, laid out as `<root>/{train,validation|val,test}/` with a `config.toml` that describes the SequenceExample schema (see `src/data/record.py`), or
- a directory or list of WebDataset-style `.tar.gz` shards (`lightcurves-*.tar.gz`, tensors stored with torch). This is why `pretrain.py` imports `torch` before `tensorflow`.

The pipeline is: filter → `to_windows` (split into `window_size` chunks, or randomly sample one with `sampling`) → normalize → mask (`probed`/`rs`/`same` fractions) → `padded_batch` → `format_inp_astromer`, which yields `({'input','times','mask_in'}, {'target','mask_out','w_error','lcid'})`. Classification mode (and embedding extraction) uses `probed=1, random=0, same=0`.

## Training loop and checkpoints

`src/training/utils.py` `train()` is a custom loop (not `model.fit`) with early stopping and TensorBoard logging. It writes these to the experiment dir:
- `out.weights.h5` and `best/out.weights.h5` for the best validation RMSE
- `latest/out.weights.h5` and `latest/optimizer_state.pkl` for resuming

All writes go to a temp file followed by `os.replace` so that a cluster preemption cannot leave a truncated file. Keep that pattern. On resume, the best weights are copied forward into the new trial directory.
