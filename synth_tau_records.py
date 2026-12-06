#!/usr/bin/env python3
"""Fully synthetic light curves with a known correlation length, to test whether a
longer window lets the encoder capture longer correlations.

QUESTION
  Heavier black holes vary on longer timescales, but before asking whether a model can
  recover MASS, ask the simpler question underneath it: can a model with a longer
  window see a longer CORRELATION LENGTH? Here the correlation length tau is drawn
  directly, with no astrophysics in between, and every curve is synthetic (times,
  noise and signal), so nothing but tau and the nuisance parameters below varies.

  The intended comparison: pretrain a short-window model and long-window models (base
  and MHLA) on the same train/ set, then on the held-out fold_0/test/ set ask how well
  each recovers tau, e.g. a ridge fit of log tau on frozen embeddings:
      fit_regressor.py --targets t
  The prediction is that every model stops resolving tau once tau is long compared
  with what one window spans, and that point moves out with the window.

GENERATIVE MODEL (one band per source)
  x(t)     damped random walk = Ornstein-Uhlenbeck = AR(1) = a Gaussian process with
           an exponential kernel  k(dt) = SF_inf^2 / 2 * exp(-|dt| / tau).
           The kernel length IS tau. Simulated exactly on the curve's times, with a
           stationary start.
  tau      log-uniform on [--tau-min, --tau-max] days
  SF_inf   log-uniform on [--sf-min, --sf-max] mag, INDEPENDENT of tau. Without this,
           a model could read tau off the variance inside a window (a window much
           shorter than tau sees a random walk whose spread shrinks as tau grows),
           instead of off the correlation structure. Only SF_inf^2 / tau is
           identifiable from a window much shorter than tau, so a long tau stays
           hidden from a short window, as it should.
  mag      m0 + x(t) + N(0, err). err is constant per curve up to 5% scatter, drawn
           log-uniform on [--err-min, --err-max]; m0 ~ N(--m0, --m0-scatter). The
           loader zero-means each window, so m0 carries nothing.
  times    regular: t_k = mjd0 + k * --dt, k = 0 .. --n-points - 1, optionally jittered
           by up to +/- --dt-jitter * dt. A W-point window then spans (W - 1) * dt
           days, the same for every curve.

  --n-points defaults to 1000, the longest window in the study. At extraction a short
  model's windows are averaged per curve (extract_embeddings.py), so every model sees
  exactly the same 1000 points and differs only in how many it attends over at once.

LABELS
  lc_index.csv (one row per curve) has the columns fit_regressor.py needs (lcid,
  source_id, band, band_name and the photometric stats) and the truth:
    LOGTAU   log10 tau [days]   (fit_regressor.py target t)
    tau, sf_inf, err_curve, m0, dt
    tau_bin  short / medium / long, split at --tau-edges days (default 20 and 200:
             "short" fits 10+ times into a 200-point window, "long" is longer than
             that window spans, at dt = 1 d)
  diagnostics.csv gives, per 0.25 dex bin of tau, the span of a --diag-windows window
  in units of tau.

OUTPUT (under --out; each part is skipped when its count is 0)
  train/, validation/   pretraining set, loaded by pretrain.py --data <out>
  fold_0/test/          labelled evaluation set, for extract_embeddings.py
  each with *.record shards, config.toml and lc_index.csv. The parts use different
  random streams. Each shard is written to a temporary file and renamed when complete.

    python synth_tau_records.py --out data/records/synth_tau
    python -m presentation.pipelines.pipeline_0.pretrain --data data/records/synth_tau \\
        --exp-name synthtau_6_5e-5_base_256_200_K_baseline --window-size 200 ...
    python -m extract_embeddings --pt-model <...>/pretraining \\
        --data data/records/synth_tau/fold_0 --subset test --out emb_synthtau_200.npz
    python fit_regressor.py --emb emb_synthtau_*.npz \\
        --index data/records/synth_tau/fold_0/test/lc_index.csv --targets t

Needs TensorFlow (the root uv env: source activate_env.sh).
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from synth_drw_records import BAND, BAND_NAME, sequence_example, simulate_drw, write_config

import tensorflow as tf  # noqa: E402  (after synth_drw_records sets the TF log level)
import toml  # noqa: E402


def log_uniform(lo, hi, n, rng):
    return 10 ** rng.uniform(np.log10(lo), np.log10(hi), n)


def make_times(n_curves, args, rng):
    k = np.arange(args.n_points, dtype=np.float64)
    t = np.broadcast_to(args.mjd0 + k * args.dt, (n_curves, args.n_points)).copy()
    if args.dt_jitter > 0:
        t += rng.uniform(-args.dt_jitter, args.dt_jitter, t.shape) * args.dt
        t.sort(axis=1)
    return t


def tau_bins(tau, edges):
    names = ["short", "medium", "long"] if len(edges) == 2 else \
        [f"bin{i}" for i in range(len(edges) + 1)]
    return np.array(names)[np.searchsorted(edges, tau, side="right")]


def make_part(name, n, subdir, args, seed):
    rng = np.random.default_rng(seed)
    out_dir = os.path.join(args.out, subdir)
    os.makedirs(out_dir, exist_ok=True)
    write_config(out_dir)
    rows, t_start, shard, done = [], time.time(), 0, 0
    while done < n:
        k = min(args.shard_size, n - done)
        path = os.path.join(out_dir, f"{shard:04d}.record")
        tau = log_uniform(args.tau_min, args.tau_max, k, rng)
        sf_inf = log_uniform(args.sf_min, args.sf_max, k, rng)
        err_curve = log_uniform(args.err_min, args.err_max, k, rng)
        m0 = rng.normal(args.m0, args.m0_scatter, k)
        times = make_times(k, args, rng)
        xs = []
        for b in range(0, k, args.sim_batch):
            sl = slice(b, b + args.sim_batch)
            xs += simulate_drw(list(times[sl]), tau[sl], sf_inf[sl], rng)
        bins = tau_bins(tau, args.tau_edges)
        tmp = path + ".tmp"
        with tf.io.TFRecordWriter(tmp) as writer:
            for i, (mjd, x) in enumerate(zip(times, xs)):
                err = err_curve[i] * 10 ** rng.normal(0, 0.02, mjd.size)
                mag = m0[i] + x + err * rng.standard_normal(mjd.size)
                sid = f"tau{seed}{done + i:08d}"
                lcid = f"{sid}_b{BAND}"
                writer.write(sequence_example(lcid, mjd, mag, err).SerializeToString())
                rows.append(dict(
                    lcid=lcid, source_id=sid, band=BAND, band_name=BAND_NAME,
                    n_points=mjd.size, mjd_min=mjd[0], mjd_max=mjd[-1],
                    mag_mean=mag.mean(), mag_std=mag.std(), err_med=np.median(err),
                    mag_skew=skew(mag), mag_kurt=kurtosis(mag),
                    LOGTAU=np.log10(tau[i]), tau=tau[i], tau_bin=bins[i],
                    sf_inf=sf_inf[i], err_curve=err_curve[i], m0=m0[i], dt=args.dt))
        os.replace(tmp, path)
        done += k
        shard += 1
        print(f"[{name}] {done}/{n} curves, {shard} shards, "
              f"{time.time() - t_start:.0f}s", flush=True)
    index = pd.DataFrame(rows)
    index.to_csv(os.path.join(out_dir, "lc_index.csv"), index=False)
    return index


def diagnostics(index, args):
    """Per 0.25 dex of tau: count, bin label, and the span of a W-point window / tau."""
    lo, hi = np.log10(args.tau_min), np.log10(args.tau_max)
    edges = np.arange(np.floor(lo * 4) / 4, hi + 0.25, 0.25)
    idx = index.assign(lbin=pd.cut(index.LOGTAU, edges))
    out = []
    for b, g in idx.groupby("lbin", observed=True):
        tau_med = g.tau.median()
        row = {"log_tau_bin": str(b), "n": len(g), "tau_med": tau_med,
               "tau_bin": g.tau_bin.mode().iat[0]}
        for w in args.diag_windows:
            row[f"span_over_tau_{w}"] = (min(w, args.n_points) - 1) * args.dt / tau_med
        out.append(row)
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--n-train", type=int, default=100_000)
    p.add_argument("--n-val", type=int, default=10_000)
    p.add_argument("--n-eval", type=int, default=20_000)
    p.add_argument("--n-points", type=int, default=1000, help="points per curve")
    p.add_argument("--dt", type=float, default=1.0, help="days between points")
    p.add_argument("--dt-jitter", type=float, default=0.0,
                   help="jitter each time by up to +/- this fraction of dt")
    p.add_argument("--mjd0", type=float, default=58000.0)
    p.add_argument("--tau-min", type=float, default=2.0, help="days")
    p.add_argument("--tau-max", type=float, default=4000.0, help="days")
    p.add_argument("--tau-edges", type=float, nargs="+", default=[20.0, 200.0],
                   help="days; two edges give short / medium / long")
    p.add_argument("--sf-min", type=float, default=0.05, help="mag")
    p.add_argument("--sf-max", type=float, default=0.5, help="mag")
    p.add_argument("--err-min", type=float, default=0.01,
                   help="mag; set both to 0 for noiseless curves")
    p.add_argument("--err-max", type=float, default=0.05, help="mag")
    p.add_argument("--m0", type=float, default=19.0)
    p.add_argument("--m0-scatter", type=float, default=0.5)
    p.add_argument("--diag-windows", type=int, nargs="+", default=[200, 400, 800, 1000])
    p.add_argument("--shard-size", type=int, default=20_000)
    p.add_argument("--sim-batch", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.tau_min <= 0 or args.tau_max <= args.tau_min:
        p.error("need 0 < --tau-min < --tau-max")
    if args.sf_min <= 0 or args.sf_max < args.sf_min:
        p.error("need 0 < --sf-min <= --sf-max")
    if args.err_max == 0:
        args.err_min = args.err_max = 1e-6   # the loader's error weighting needs err > 0
    elif args.err_min <= 0 or args.err_max < args.err_min:
        p.error("need 0 < --err-min <= --err-max (or both 0)")
    if args.dt_jitter >= 0.5:
        p.error("--dt-jitter must be < 0.5 so the times stay in order")
    args.tau_edges = sorted(args.tau_edges)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "generator_args.toml"), "w") as fh:
        toml.dump(vars(args), fh)

    last = None
    for name, n, sub, off in (("train", args.n_train, "train", 1),
                              ("validation", args.n_val, "validation", 2),
                              ("eval", args.n_eval, os.path.join("fold_0", "test"), 3)):
        if n > 0:
            last = make_part(name, n, sub, args, seed=args.seed * 10 + off)
    if last is not None:
        diag = diagnostics(last, args)
        diag.to_csv(os.path.join(args.out, "diagnostics.csv"), index=False)
        with pd.option_context("display.width", 200, "display.precision", 2):
            print(diag.to_string(index=False))


if __name__ == "__main__":
    main()
