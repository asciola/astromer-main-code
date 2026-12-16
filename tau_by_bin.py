#!/usr/bin/env python3
"""Per-tau-bin comparison of short- and long-window models on the synthetic tau sets.

Reads the predictions.csv that fit_regressor.py --targets t writes (synth_tau_records.py
data) and asks: does a longer window recover log tau better, and by more than the
models vary from one training run to the next?

MODELS AND REPEATS
  Models are grouped by their experiment name with any _r<N>_ repeat tag removed, so
  synthtaudiff_r1_full_..._200_K_baseline and synthtaudiff_r2_full_..._200_K_baseline
  are two repeats of one configuration. The window and latent size come from the end
  of the name, parsed as plot_window_trend.py does (..._base_<bs>_<W>_K_baseline,
  ..._K_01_<latent>_<W>). Other rows, such as fit_regressor's "CONTROL: summary
  stats only", are shown for reference.

TABLES (log tau bins; --bin-width dex)
  rmse    per configuration: mean RMSE of log tau over repeats, and their spread
          (max - min). The spread is the run-to-run noise.
  gap     per family (base, latent N): RMSE(shortest window) - RMSE(longest),
          positive when the longer window is better. Marked * when it exceeds the
          larger of the two windows' repeat spreads (a rough test with 2-3 repeats).
  mean prediction
          per configuration, averaged over repeats, and for the reference rows (the
          control), next to the true mean log tau of each bin (not the bin midpoint:
          the first and last bins are usually only partly filled). A model that cannot
          measure tau in a bin predicts about the middle of the range there, so its
          row flattens out. That matters because per-bin RMSE in the MIDDLE of the range flatters
          such a model: guessing the middle is nearly right there.

REFERENCE (--records, optional, needs TensorFlow)
  A model-free estimate of how well each window size COULD do: the structure
  function at every lag shorter than the window (mean squared difference of points
  that far apart, plus the variance), measured inside each window and averaged over
  the curve's windows, as extraction averages a model's windows. A gradient-boosted
  regressor on those features, cross-validated, gives per-bin RMSE. It approximates
  the best estimator, it is not a bound, but a model well above it in some bin has
  room to improve there, and if the reference shows no gap between windows the data
  cannot show a window effect. It uses magnitudes and times only, as the encoder does.

OUTPUT
  Tables to stdout. --out-csv writes the long-format table (bin, model or config,
  quantity, value). --plot draws RMSE vs log tau: one line per configuration with the
  repeat range shaded, the reference dashed in the same colour, the control in grey.

    python tau_by_bin.py --pred results_synthtaudiff/predictions.csv \\
        --records <data>/synth_tau_diff/fold_0/test \\
        --index <data>/synth_tau_diff/fold_0/test/lc_index.csv \\
        --plot tau_by_bin.png --out-csv tau_by_bin.csv
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

PAT_LATENT = re.compile(r"_K_01_(\d+)_(\d+)$")       # same as plot_window_trend.py
PAT_BASE = re.compile(r"_base_\d+_(\d+)_K_baseline$")
PAT_REPEAT = re.compile(r"_r(\d+)_")


def parse_model(name):
    """(config, family, window, repeat) or None for rows that are not a model."""
    m = PAT_REPEAT.search(name)
    repeat = int(m.group(1)) if m else 1
    config = PAT_REPEAT.sub("_", name, count=1) if m else name
    if (m := PAT_LATENT.search(name)):
        return config, f"latent {m.group(1)}", int(m.group(2)), repeat
    if (m := PAT_BASE.search(name)):
        return config, "base", int(m.group(1)), repeat
    return None


def bin_edges(y, width):
    lo = np.floor(y.min() / width) * width
    hi = np.ceil(y.max() / width) * width
    return np.round(np.arange(lo, hi + width / 2, width), 6)


def per_bin(df, edges):
    """RMSE, mean prediction, mean true value and n per bin for one model's rows."""
    b = pd.cut(df.t_true, edges)
    g = df.assign(se=(df.t_pred - df.t_true) ** 2).groupby(b, observed=False)
    return pd.DataFrame({"rmse": g.se.mean() ** 0.5, "mean_pred": g.t_pred.mean(),
                         "mean_true": g.t_true.mean(), "n": g.size()})


# --- the model-free reference ---------------------------------------------------

def read_curves(records_dir):
    """lcid -> (mjd, mag) from a records directory. Needs TensorFlow."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    files = sorted(glob.glob(os.path.join(records_dir, "*.record")))
    if not files:
        sys.exit(f"no *.record files in {records_dir}")
    ctx = {"ID": tf.io.FixedLenFeature([], tf.string)}
    seq = {k: tf.io.VarLenFeature(tf.float32) for k in ("mjd", "mag")}
    out = {}
    for raw in tf.data.TFRecordDataset(files):
        c, s = tf.io.parse_single_sequence_example(raw, ctx, seq)
        mjd, mag = (tf.sparse.to_dense(s[k]).numpy().ravel().astype(np.float64)
                    for k in ("mjd", "mag"))
        o = np.argsort(mjd, kind="stable")
        out[c["ID"].numpy().decode()] = (mjd[o], mag[o])
    return out


LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)


def window_features(mag, w):
    """Log structure function at lags < w and log variance, inside consecutive
    w-point windows, averaged over the windows. Lags count points, not days: the
    synthetic sets have a regular cadence."""
    n = mag.size
    w = min(w, n)
    starts = range(0, n - w + 1, w)
    wins = [mag[s:s + w] for s in starts]
    f = [np.log10(np.mean([np.mean((x[lag:] - x[:-lag]) ** 2) for x in wins]) + 1e-12)
         for lag in LAGS if lag < w]
    f.append(np.log10(np.mean([x.var() for x in wins]) + 1e-12))
    return f


def reference(curves, index, windows, edges, seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import KFold, cross_val_predict
    idx = index.set_index("lcid")
    lcids = [k for k in curves if k in idx.index]
    if not lcids:
        sys.exit("no lcid in --records matches --index")
    y = idx.loc[lcids, "LOGTAU"].to_numpy(dtype=float)
    out = {}
    for w in windows:
        X = np.array([window_features(curves[k][1], w) for k in lcids])
        pred = cross_val_predict(HistGradientBoostingRegressor(max_iter=300, random_state=seed),
                                 X, y, cv=KFold(5, shuffle=True, random_state=seed))
        out[w] = per_bin(pd.DataFrame({"t_true": y, "t_pred": pred}), edges)
        print(f"[reference] W={w}: {len(lcids):,} curves, overall RMSE "
              f"{np.sqrt(np.mean((pred - y) ** 2)):.3f}", flush=True)
    return out


# --- main -----------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", required=True, help="predictions.csv from fit_regressor.py")
    p.add_argument("--head", default=None,
                   help="only rows with this head (ridge, mlp...) if the file has several")
    p.add_argument("--bin-width", type=float, default=0.5, help="dex of log tau")
    p.add_argument("--records", default=None,
                   help="the evaluation records dir (fold_0/test), for the reference")
    p.add_argument("--index", default=None, help="its lc_index.csv (needed with --records)")
    p.add_argument("--out-csv", default=None)
    p.add_argument("--plot", default=None, help="PNG path")
    args = p.parse_args()
    if args.records and not args.index:
        p.error("--records needs --index (for the true tau of each curve)")

    pred = pd.read_csv(args.pred, dtype={"source_id": str})
    if not {"t_true", "t_pred"} <= set(pred.columns):
        sys.exit(f"{args.pred} has no t_true / t_pred: was it fitted with --targets t?")
    if args.head:
        pred = pred[pred["head"] == args.head]
    heads = pred["head"].unique() if "head" in pred.columns else []
    if len(heads) > 1:
        sys.exit(f"{args.pred} mixes heads {list(heads)}: pick one with --head")
    edges = bin_edges(pred.t_true, args.bin_width)

    models, refs = {}, {}
    for name, g in pred.groupby("model"):
        (models if parse_model(name) else refs)[name] = per_bin(g, edges)
    if not models:
        sys.exit("no model names in the expected form (..._base_<bs>_<W>_K_baseline "
                 "or ..._K_01_<latent>_<W>)")

    configs = {}
    for name in models:
        cfg, fam, w, r = parse_model(name)
        configs.setdefault(cfg, {"family": fam, "window": w, "runs": {}})["runs"][r] = name
    order = sorted(configs, key=lambda c: (configs[c]["family"] != "base",
                                           configs[c]["family"], configs[c]["window"]))
    label = {c: f'{configs[c]["family"]} W={configs[c]["window"]}' for c in order}

    bins = models[next(iter(models))].index
    tab, spread, meanp = {}, {}, {}
    for c in order:
        runs = [models[n] for n in configs[c]["runs"].values()]
        r = pd.concat([x.rmse for x in runs], axis=1)
        tab[c], spread[c] = r.mean(axis=1), r.max(axis=1) - r.min(axis=1)
        meanp[c] = pd.concat([x.mean_pred for x in runs], axis=1).mean(axis=1)

    ref = {}
    if args.records:
        curves = read_curves(args.records)
        index = pd.read_csv(args.index, dtype={"lcid": str, "source_id": str})
        ref = reference(curves, index, sorted({configs[c]["window"] for c in order}), edges)

    n_bin = models[next(iter(models))].n
    # true mean log tau per bin, over all rows (every model has the same sources)
    true_mean = pred.groupby(pd.cut(pred.t_true, edges), observed=False).t_true.mean()
    keep = n_bin > 0
    pd.set_option("display.width", 250)

    # rmse table
    print(f"\nRMSE of log tau per bin (mean over repeats; +/- half the max-min spread). "
          f"Repeats: " + ", ".join(f'{label[c]} x{len(configs[c]["runs"])}' for c in order))
    rows = {}
    for c in order:
        nrun = len(configs[c]["runs"])
        rows[label[c]] = [f"{m:.2f}" + (f" +/-{s / 2:.2f}" if nrun > 1 else "")
                          for m, s in zip(tab[c], spread[c])]
    for w, rr in ref.items():
        rows[f"reference W={w}"] = [f"{v:.2f}" for v in rr.rmse]
    for name, rr in refs.items():
        rows[name[:28]] = [f"{v:.2f}" for v in rr.rmse]
    rows["n"] = n_bin.tolist()
    print(pd.DataFrame(rows, index=bins.astype(str))[keep.to_numpy()].to_string())

    # gap table
    fams = {}
    for c in order:
        fams.setdefault(configs[c]["family"], []).append(c)
    gaps = {}
    for fam, cs in fams.items():
        if len(cs) < 2:
            continue
        lo, hi = cs[0], cs[-1]
        gap = tab[lo] - tab[hi]
        noise = np.maximum(spread[lo], spread[hi])
        multi = len(configs[lo]["runs"]) > 1 and len(configs[hi]["runs"]) > 1
        key = f'{fam}: W={configs[lo]["window"]} - W={configs[hi]["window"]}'
        gaps[key] = [f"{g:+.2f}" + ("*" if multi and g > s else "") for g, s in zip(gap, noise)]
        if ref:
            wl, wh = configs[lo]["window"], configs[hi]["window"]
            gaps[f"reference: W={wl} - W={wh}"] = [
                f"{v:+.2f}" for v in ref[wl].rmse - ref[wh].rmse]
    if gaps:
        print("\nGap in RMSE, shortest minus longest window (positive = longer is better;"
              " * = larger than the repeat spread)")
        print(pd.DataFrame(gaps, index=bins.astype(str))[keep.to_numpy()].to_string())

    # mean prediction table
    mp = {label[c]: [f"{v:.2f}" for v in meanp[c]] for c in order}
    for name, rr in refs.items():
        mp[name[:28]] = [f"{v:.2f}" for v in rr.mean_pred]
    mp["true (bin mean)"] = [f"{v:.2f}" for v in true_mean]
    print("\nMean predicted log tau per bin (a row that stops rising = the model is blind there)")
    print(pd.DataFrame(mp, index=bins.astype(str))[keep.to_numpy()].to_string())

    if args.out_csv:
        long = []
        for c in order:
            for b, m, s, mpv in zip(bins.astype(str), tab[c], spread[c], meanp[c]):
                long += [(b, label[c], "rmse_mean", m), (b, label[c], "rmse_spread", s),
                         (b, label[c], "mean_pred", mpv)]
            for r, n in configs[c]["runs"].items():
                for b, v in zip(bins.astype(str), models[n].rmse):
                    long.append((b, n, "rmse", v))
        for w, rr in ref.items():
            for b, v in zip(bins.astype(str), rr.rmse):
                long.append((b, f"reference W={w}", "rmse", v))
        for name, rr in refs.items():
            for b, v, mpv in zip(bins.astype(str), rr.rmse, rr.mean_pred):
                long += [(b, name, "rmse", v), (b, name, "mean_pred", mpv)]
        for b, v in zip(bins.astype(str), true_mean):
            long.append((b, "true", "mean_true", v))
        pd.DataFrame(long, columns=["bin", "model", "quantity", "value"]).to_csv(
            args.out_csv, index=False)
        print(f"\nwrote {args.out_csv}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x = true_mean.to_numpy()[keep.to_numpy()]   # partly filled end bins sit at their data
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        styles = {"base": "-"}
        for i, c in enumerate(order):
            col = colors[i % len(colors)]
            m = tab[c].to_numpy()[keep.to_numpy()]
            s = spread[c].to_numpy()[keep.to_numpy()]
            ls = styles.get(configs[c]["family"], "-.")
            ax.plot(x, m, ls, color=col, marker="o", ms=4,
                    label=f'{label[c]} (x{len(configs[c]["runs"])})')
            if len(configs[c]["runs"]) > 1:
                ax.fill_between(x, m - s / 2, m + s / 2, color=col, alpha=0.2, lw=0)
            w = configs[c]["window"]
            if w in ref:
                ax.plot(x, ref[w].rmse.to_numpy()[keep.to_numpy()], "--", color=col, lw=1,
                        label=f"reference W={w}")
                ref.pop(w)   # draw each reference once, in its first model's colour
        for name, rr in refs.items():
            ax.plot(x, rr.rmse.to_numpy()[keep.to_numpy()], ":", color="0.5",
                    label=name[:40])
        ax.set_xlabel(r"true $\log_{10}\,\tau$ [days]")
        ax.set_ylabel(r"RMSE of $\log_{10}\,\tau$ [dex]")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()
