"""CRPS and CRPSS of a nested-CV run, per outer test year and pooled.

Every day of the record is forecast by the model of its own outer test year, so
the pooled series covers all days exactly once and no day was ever seen in
training. For each test year T:

    model  CRPS of the CSGD forecast in
           output/<run>/outer_<T>/final_model/params_UNet_*_k<T>_test.npy
    raw    fair CRPS of the NCMRWF ensemble members (23 in the released data)
    ref    optionally, another run of this repository, for a like-for-like
           comparison (--ref_run)

    CRPSS = 1 - mean CRPS / mean reference CRPS

averaged over the land pixel-days of T. The per-pixel-day raw CRPS is cached in
the run's scoring directory, since it is the same for every run and is by far
the most expensive part of the calculation.

Outputs, under output/<run>/scoring/ and output/plots/CRPSS_raw/:
    CRPS_<run>_test<T>.npy           per-pixel-day CRPS of this run
    CRPS_raw_test<T>.npy             per-pixel-day fair CRPS of the raw ensemble
    nested_scores.csv                per-year rows and a pooled row
    CRPSS_test<T>_<run>_vs_raw.png   per-year map against the raw ensemble
    CRPSS_pooled_<first>_<last>_*.png  pooled map over every test year

    python3 score_nested_cv.py nested_cv_3seed --data_dir <data>
"""

import argparse
import glob
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(REPO_ROOT, "utils"))

from maps import domain_grid, plot_crpss_map                         # noqa: E402
from scores import CRPS_fair                                         # noqa: E402
from unet_india import CRPS_csgd                                     # noqa: E402

DEFAULT_DATA_DIR = os.environ.get("UNET_DATA_DIR", os.path.join(REPO_ROOT, "data"))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", nargs="?", default="nested_cv",
                        help="Run directory under output/ to score.")
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--years", type=str, default="2019,2020,2021,2022,2023,2024")
    parser.add_argument("--ref_run", type=str, default=None,
                        help="Another run under output/ to compare against; its "
                             "scoring/CRPS_<ref_run>_test<year>.npy files must exist.")
    return parser


def guard(path):
    """Refuse to write anywhere outside this repository; the input data are read-only."""
    resolved = os.path.realpath(path)
    if not resolved.startswith(os.path.realpath(REPO_ROOT) + os.sep):
        raise AssertionError(f"refusing to write outside {REPO_ROOT}: {resolved}")
    return path


def model_crps(params, Y):
    """Per-pixel-day CRPS of the CSGD forecast, NaN at sea points."""
    crps = np.asarray(CRPS_csgd(params[..., 0:1], params[..., 1:2], params[..., 2:3],
                                Y, fit=False, mean=False))
    return np.where(np.isfinite(Y), crps, np.nan)


def raw_crps(members, Y, cache_path):
    """Fair CRPS of the raw ensemble, computed once and then read from the cache."""
    if os.path.exists(cache_path):
        crps = np.load(cache_path)
        if crps.shape != Y.shape:
            raise AssertionError(f"{cache_path}: {crps.shape} != {Y.shape}")
        if not np.array_equal(np.isnan(crps), np.isnan(Y)):
            raise AssertionError(f"{cache_path}: mask differs from the observations")
        return crps
    crps = np.where(np.isfinite(Y), np.asarray(CRPS_fair(members, Y)), np.nan)
    np.save(guard(cache_path), crps)
    return crps


def find_params(run_dir, test_year):
    """The single parameter file of an outer fold."""
    hits = glob.glob(os.path.join(run_dir, f"outer_{test_year}", "final_model",
                                  f"params_UNet_*_k{test_year}_test.npy"))
    if len(hits) != 1:
        sys.exit(f"test year {test_year}: expected exactly 1 parameter file, found {hits}")
    return hits[0]


def write_csv(path, rows, first_column="year"):
    keys = sorted({k for row in rows for k in row}, key=lambda k: (k != first_column, k))
    with open(guard(path), "w") as f:
        f.write(",".join(keys) + "\n")
        for row in rows:
            f.write(",".join(f"{row[k]:.6f}" if isinstance(row.get(k), float)
                             else str(row.get(k, "")) for k in keys) + "\n")


def main():
    args = build_parser().parse_args()
    years = [int(y) for y in args.years.split(",")]

    run_dir = os.path.join(REPO_ROOT, "output", args.run)
    scoring_dir = os.path.join(run_dir, "scoring")
    maps_dir = os.path.join(REPO_ROOT, "output", "plots", "CRPSS_raw")
    os.makedirs(guard(scoring_dir), exist_ok=True)
    os.makedirs(guard(maps_dir), exist_ok=True)

    year_labels = np.load(os.path.join(args.data_dir, "trainval_dow.npy"))
    Y_all = np.load(os.path.join(args.data_dir, "Y_trainval.npy")).astype(np.float32)
    raw_all = np.load(os.path.join(args.data_dir, "X_raw_trainval.npy"), mmap_mode="r")
    lats, lons = domain_grid(*Y_all.shape[1:])

    rows, pooled = [], {"model": [], "raw": [], "ref": []}

    for test_year in years:
        selected = year_labels == test_year
        Y = Y_all[selected]
        land = np.isfinite(Y)
        print(f"\ntest year {test_year}: {selected.sum()} days, "
              f"{land.sum():,} land pixel-days", flush=True)

        params = np.load(find_params(run_dir, test_year)).astype(np.float32)
        crps_model = model_crps(params, Y)
        np.save(guard(os.path.join(scoring_dir, f"CRPS_{args.run}_test{test_year}.npy")),
                crps_model)

        crps_raw = raw_crps(np.asarray(raw_all[np.where(selected)[0]]).astype(np.float32),
                            Y, os.path.join(scoring_dir, f"CRPS_raw_test{test_year}.npy"))

        crps_ref = None
        if args.ref_run:
            ref_file = os.path.join(REPO_ROOT, "output", args.ref_run, "scoring",
                                    f"CRPS_{args.ref_run}_test{test_year}.npy")
            crps_ref = np.load(ref_file) if os.path.exists(ref_file) else None
            if crps_ref is None:
                print(f"  reference run {args.ref_run}: {ref_file} not found, skipped")

        pooled["model"].append(crps_model)
        pooled["raw"].append(crps_raw)
        pooled["ref"].append(crps_ref)

        mean_model, mean_raw = float(np.nanmean(crps_model)), float(np.nanmean(crps_raw))
        row = dict(year=test_year, n_days=int(selected.sum()), n_land=int(land.sum()),
                   raw_crps=mean_raw, model_crps=mean_model,
                   crpss_raw=1 - mean_model / mean_raw)

        # Maps use the time mean at each grid point, over the land pixels only.
        map_model, map_raw = np.nanmean(crps_model, axis=0), np.nanmean(crps_raw, axis=0)
        land_pixels = land.all(axis=0)
        row["px_better_raw"] = float(np.mean((1 - map_model / map_raw)[land_pixels] > 0))

        maps = [(f"{args.run}_vs_raw", map_model, map_raw)]
        if crps_ref is not None:
            mean_ref = float(np.nanmean(crps_ref))
            map_ref = np.nanmean(crps_ref, axis=0)
            row.update(ref_crps=mean_ref, ref_crpss=1 - mean_ref / mean_raw,
                       vs_ref=1 - mean_model / mean_ref)
            row["px_better_ref"] = float(np.mean((1 - map_model / map_ref)[land_pixels] > 0))
            maps.append((f"{args.run}_vs_{args.ref_run}", map_model, map_ref))

        rows.append(row)
        for name, model_map, ref_map in maps:
            plot_crpss_map(model_map, ref_map, lats, lons,
                           guard(os.path.join(maps_dir, f"CRPSS_test{test_year}_{name}.png")))

    # --- pooled over every test year: each pixel-day once, by its own model --- #
    cat_model = np.concatenate(pooled["model"])
    cat_raw = np.concatenate(pooled["raw"])
    pooled_row = dict(year="pooled", n_days=cat_model.shape[0],
                      n_land=int(np.isfinite(cat_model).sum()),
                      raw_crps=float(np.nanmean(cat_raw)),
                      model_crps=float(np.nanmean(cat_model)))
    pooled_row["crpss_raw"] = 1 - pooled_row["model_crps"] / pooled_row["raw_crps"]

    span = f"{years[0]}_{years[-1]}"
    map_model, map_raw = np.nanmean(cat_model, axis=0), np.nanmean(cat_raw, axis=0)
    plot_crpss_map(map_model, map_raw, lats, lons,
                   guard(os.path.join(maps_dir,
                                      f"CRPSS_pooled_{span}_{args.run}_vs_raw.png")))

    if all(crps is not None for crps in pooled["ref"]):
        cat_ref = np.concatenate(pooled["ref"])
        pooled_row["ref_crps"] = float(np.nanmean(cat_ref))
        pooled_row["ref_crpss"] = 1 - pooled_row["ref_crps"] / pooled_row["raw_crps"]
        pooled_row["vs_ref"] = 1 - pooled_row["model_crps"] / pooled_row["ref_crps"]
        plot_crpss_map(map_model, np.nanmean(cat_ref, axis=0), lats, lons,
                       guard(os.path.join(
                           maps_dir,
                           f"CRPSS_pooled_{span}_{args.run}_vs_{args.ref_run}.png")))

    rows.append(pooled_row)
    scores_path = os.path.join(scoring_dir, "nested_scores.csv")
    write_csv(scores_path, rows)

    print(f"\n{args.run}: CRPSS against the raw NCMRWF ensemble, per outer test year")
    print(f"{'year':>7} {'raw CRPS':>9} {'model':>8} {'CRPSS':>8} {'vs ref':>8} {'px>raw':>7}")
    for row in rows:
        print(f"{str(row['year']):>7} {row['raw_crps']:9.4f} {row['model_crps']:8.4f} "
              f"{row['crpss_raw']:+8.4f} {row.get('vs_ref', float('nan')):+8.4f} "
              f"{100 * row.get('px_better_raw', float('nan')):6.1f}%")
    print(f"\nMaps  -> {maps_dir}")
    print(f"Table -> {scores_path}")


if __name__ == "__main__":
    main()
