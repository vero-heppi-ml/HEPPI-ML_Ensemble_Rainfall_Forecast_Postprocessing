"""Pooled probabilistic verification of the nested-CV forecasts.

Every day of the record is forecast by the model of its own outer test year, so
the pooled sample covers all days exactly once and no day was seen in training.
The post-processed forecast is compared with the raw NCMRWF ensemble over land
pixel-days only.

    * reliability diagram, per threshold
    * ROC curve and the area under it, per threshold
    * Brier score, and Brier skill score against the raw ensemble and against
      the sample climatology, per threshold
    * rank histogram with the Jolliffe-Primo tests; the CSGD is sampled at K
      equally spaced quantiles so that the model and the raw ensemble both give
      K + 1 equally likely bins

Probabilities are P(Y > t) = 1 - cdf_csgd(t) for the model and the fraction of
members above t for the ensemble.

Outputs under output/plots/pooled_<first>_<last>_<run>/:
    ROC_pooled_t<t>mm.png, Reliability_pooled_t<t>mm.png
    RankHistograms_pooled.png, rank_hist_jpz.csv, pooled_scores.csv

    python3 verify_nested_cv.py nested_cv_3seed --data_dir <data> [--day_stride 3]
"""

import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(REPO_ROOT, "utils"))

from scores import JPZ_test, cdf_csgd, quantile_csgd                 # noqa: E402

DEFAULT_DATA_DIR = os.environ.get("UNET_DATA_DIR", os.path.join(REPO_ROOT, "data"))
MODEL_LABEL = "Nested-CV U-Net"
RAW_LABEL = "Raw ensemble"


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", nargs="?", default="nested_cv",
                        help="Run directory under output/ to verify.")
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--years", type=str, default="2019,2020,2021,2022,2023,2024")
    parser.add_argument("--thresholds", type=str, default="1,10,30,60,100",
                        help="Rainfall thresholds in mm for the binary scores.")
    parser.add_argument("--n_quantiles", type=int, default=17,
                        help="Pseudo-ensemble size K; the rank histogram has K + 1 bins.")
    parser.add_argument("--day_stride", type=int, default=1,
                        help="Use every n-th day; 1 uses them all.")
    return parser


def guard(path):
    """Refuse to write anywhere outside this repository."""
    resolved = os.path.realpath(path)
    if not resolved.startswith(os.path.realpath(REPO_ROOT) + os.sep):
        raise AssertionError(f"refusing to write outside {REPO_ROOT}: {resolved}")
    return path


def pool_land_pixeldays(args, years):
    """Stack the per-year forecasts over land pixel-days.

    returns  obs (n,), params (n, 3) CSGD parameters, members (n, M)
    """
    year_labels = np.load(os.path.join(args.data_dir, "trainval_dow.npy"))
    Y_all = np.load(os.path.join(args.data_dir, "Y_trainval.npy")).astype(np.float32)
    raw_all = np.load(os.path.join(args.data_dir, "X_raw_trainval.npy"), mmap_mode="r")

    obs, params, members = [], [], []
    for test_year in years:
        idx = np.where(year_labels == test_year)[0][::args.day_stride]
        Y = Y_all[idx]

        hits = glob.glob(os.path.join(REPO_ROOT, "output", args.run, f"outer_{test_year}",
                                      "final_model", f"params_UNet_*_k{test_year}_test.npy"))
        if len(hits) != 1:
            sys.exit(f"test year {test_year}: expected exactly 1 parameter file, found {hits}")

        land = np.isfinite(Y)
        obs.append(Y[land])
        params.append(np.load(hits[0]).astype(np.float32)[::args.day_stride][land])
        members.append(np.asarray(raw_all[idx]).astype(np.float32)[land])
        print(f"  pooled {test_year}: {land.sum():,} land pixel-days", flush=True)

    return np.concatenate(obs), np.concatenate(params), np.concatenate(members)


def threshold_scores(obs, params, members, thresholds, out_dir):
    """Brier scores, AUC, and the ROC and reliability figures, per threshold."""
    rho_k, rho_theta, rho_delta = params[:, 0], params[:, 1], params[:, 2]
    rows = []

    for t in thresholds:
        truth = (obs > t).astype(np.int8)
        p_model = 1.0 - cdf_csgd(t, rho_k, rho_theta, rho_delta)
        p_raw = (members > t).mean(axis=-1)

        base_rate = truth.mean()
        bs_model = float(np.mean((p_model - truth) ** 2))
        bs_raw = float(np.mean((p_raw - truth) ** 2))
        bs_clim = float(np.mean((base_rate - truth) ** 2))
        row = dict(threshold=t, base_rate=float(base_rate),
                   bs_model=bs_model, bs_raw=bs_raw, bs_clim=bs_clim,
                   bss_model_vs_raw=1 - bs_model / bs_raw,
                   bss_model_vs_clim=1 - bs_model / bs_clim,
                   bss_raw_vs_clim=1 - bs_raw / bs_clim)

        if 0 < base_rate < 1:
            row["auc_model"] = float(roc_auc_score(truth, p_model))
            row["auc_raw"] = float(roc_auc_score(truth, p_raw))
            forecasts = ((MODEL_LABEL, p_model, "C0"), (RAW_LABEL, p_raw, "C1"))

            fig, ax = plt.subplots(figsize=(5, 5))
            for label, p, colour in forecasts:
                false_alarm, hit_rate, _ = roc_curve(truth, p)
                ax.plot(false_alarm, hit_rate, colour, lw=2,
                        label=f"{label} (AUC {roc_auc_score(truth, p):.3f})")
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.set_xlabel("False alarm rate")
            ax.set_ylabel("Hit rate")
            ax.set_title(f"ROC, rain > {t:g} mm (pooled, land)")
            ax.legend(loc="lower right")
            fig.tight_layout()
            fig.savefig(guard(f"{out_dir}/ROC_pooled_t{t:g}mm.png"), dpi=200)
            plt.close(fig)

            # Reliability: observed frequency against forecast probability, in
            # ten equally wide probability bins.
            edges = np.linspace(0, 1, 11)
            fig, ax = plt.subplots(figsize=(5, 5))
            for label, p, colour in forecasts:
                b = np.clip(np.digitize(p, edges) - 1, 0, 9)
                occupied = [i for i in range(10) if (b == i).any()]
                ax.plot([p[b == i].mean() for i in occupied],
                        [truth[b == i].mean() for i in occupied],
                        "o-", color=colour, lw=2, label=label)
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.axhline(base_rate, color="grey", ls=":", lw=1,
                       label=f"base rate {base_rate:.3f}")
            ax.set_xlabel("Forecast probability")
            ax.set_ylabel("Observed frequency")
            ax.set_title(f"Reliability, rain > {t:g} mm (pooled, land)")
            ax.legend(loc="upper left", fontsize=8)
            fig.tight_layout()
            fig.savefig(guard(f"{out_dir}/Reliability_pooled_t{t:g}mm.png"), dpi=200)
            plt.close(fig)

        rows.append(row)
        print(f"  t={t:>5g} mm: base rate {base_rate:.4f} | "
              f"BSS vs raw {row['bss_model_vs_raw']:+.4f} | "
              f"BSS vs climatology {row['bss_model_vs_clim']:+.4f}", flush=True)
    return rows


def rank_histograms(obs, params, members, n_quantiles, out_dir, seed=42):
    """Rank histograms of the model pseudo-ensemble and of the raw ensemble."""
    rng = np.random.default_rng(seed)
    levels = (np.arange(1, n_quantiles + 1) / (n_quantiles + 1)).astype(np.float32)

    model_ens = np.stack([quantile_csgd(p, params[:, 0], params[:, 1], params[:, 2])
                          for p in levels], axis=-1)
    # The same number of raw members, drawn once, so both histograms have the
    # same number of bins and the same sampling noise.
    raw_ens = members[:, rng.choice(members.shape[-1], n_quantiles, replace=False)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    results = {}
    for ax, (label, forecast) in zip(axes, ((MODEL_LABEL, model_ens), (RAW_LABEL, raw_ens))):
        # Rank of the observation among the members, ties broken at random.
        both = np.concatenate([obs[:, None], forecast], axis=-1)
        low = rankdata(both, method="min", axis=-1)[:, 0]
        high = rankdata(both, method="max", axis=-1)[:, 0]
        rank = rng.integers(low, high + 1) - 1

        counts = np.bincount(rank, minlength=n_quantiles + 1)[:n_quantiles + 1]
        # JPZ_test expects counts shaped (bins, cases) and returns one row per case.
        results[label] = JPZ_test(counts[:, None].astype(float)).iloc[0].to_dict()

        ax.bar(np.arange(n_quantiles + 1), counts / counts.sum(),
               color="C0" if label == MODEL_LABEL else "C1")
        ax.axhline(1 / (n_quantiles + 1), color="k", ls="--", lw=1)
        ax.set_title(f"{label}\nchi2 = {results[label]['X2']:.0f} "
                     f"(p = {results[label]['pearson']:.3g})")
        ax.set_xlabel("Rank")
        ax.set_ylabel("Relative frequency")

    fig.suptitle("Rank histograms, pooled over all test years (land)")
    fig.tight_layout()
    fig.savefig(guard(f"{out_dir}/RankHistograms_pooled.png"), dpi=200)
    plt.close(fig)

    print("\nJolliffe-Primo rank-histogram test:")
    for label, result in results.items():
        print(f"  {label:18s} X2={result['X2']:12.0f} pearson={result['pearson']:.3g} "
              f"linear={result['linear']:.3g} squared={result['squared']:.3g} "
              f"wave={result['wave']:.3g}")
    return results


def write_csv(path, rows, first_column):
    keys = sorted({k for row in rows for k in row}, key=lambda k: (k != first_column, k))
    with open(guard(path), "w") as f:
        f.write(",".join(keys) + "\n")
        for row in rows:
            f.write(",".join(f"{row[k]:.6f}" if isinstance(row.get(k), float)
                             else str(row.get(k, "")) for k in keys) + "\n")


def main():
    args = build_parser().parse_args()
    years = [int(y) for y in args.years.split(",")]
    thresholds = [float(t) for t in args.thresholds.split(",")]

    out_dir = os.path.join(REPO_ROOT, "output", "plots",
                           f"pooled_{years[0]}_{years[-1]}_{args.run}")
    os.makedirs(guard(out_dir), exist_ok=True)

    obs, params, members = pool_land_pixeldays(args, years)
    print(f"pooled total: {len(obs):,} land pixel-days from {len(years)} test years"
          f"{'' if args.day_stride == 1 else f' (every {args.day_stride}th day)'}", flush=True)

    rows = threshold_scores(obs, params, members, thresholds, out_dir)
    results = rank_histograms(obs, params, members, args.n_quantiles, out_dir)

    write_csv(os.path.join(out_dir, "pooled_scores.csv"), rows, "threshold")
    write_csv(os.path.join(out_dir, "rank_hist_jpz.csv"),
              [dict(model=label, **result) for label, result in results.items()], "model")
    print(f"\nFigures and score tables -> {out_dir}")


if __name__ == "__main__":
    main()
