"""Generate the synthetic data set in data/synthetic/ from nothing but a seed.

This variant of the repository carries no real data at all. The arrays it
writes have the same names, shapes, dtypes and axis order as the NCMRWF/IMD
inputs, so every stage of the pipeline runs on them unchanged, but the numbers
are simulated: no observation, forecast or grid point here comes from NCMRWF,
IMD or anywhere else.

What the simulation reproduces, because the pipeline depends on it:

    * a land/sea mask, with the sea NaN in the observations, so the masking of
      the loss and of every score is exercised
    * a smooth spatial climatology, so the per-pixel scalers and the location
      climatology channels have something to remove
    * zero-inflated, heavy-tailed daily rainfall, so the CSGD has a point mass
      at zero and a long right tail to fit, and so every verification threshold
      up to 100 mm has a non-zero base rate
    * an ensemble that is informative but wrong in the two ways post-processing
      exists to correct: a wet bias and too little spread, so there is a defect
      in the raw forecast for the network to find

Whether the network actually finds it in the two or three epochs of the smoke
test is another matter, and in practice it often does not: see the note on what
the run produces in data/synthetic/README.md. The point of this data set is
that the pipeline runs, not that it wins.

Rainfall is built from a latent field z: the rain rate is clim * exp(z) where
clim is the per-pixel climatological mean. The truth and the forecast share
part of their latent field, which is where the forecast's skill comes from:

    z_truth    = latent_scale * anomaly_t + synoptic_t + year_offset
    z_forecast = rho * z_truth + sqrt(1 - rho^2) * independent_t
    z_member   = z_forecast + N(0, member_spread)

With --member_spread below the forecast's actual error the ensemble is
underdispersive, and --wet_bias multiplies every member, so the raw ensemble is
systematically too wet.

    python3 make_synthetic_data.py --dest ../data/synthetic
"""

import argparse
import json
import os

import numpy as np
from scipy.ndimage import gaussian_filter

LAT0, LON0, GRID_STEP = 6.5, 66.5, 0.25     # as in utils/maps.py
STAT_NAMES = ["min", "mean", "max", "std"]


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "synthetic"),
                        help="Where to write the arrays (default: ../data/synthetic).")
    parser.add_argument("--size", type=int, default=32,
                        help="Side of the square grid; a multiple of 2 ** depth.")
    parser.add_argument("--years", type=str, default="2019,2020,2021,2022,2023,2024",
                        help="Years to generate; every one becomes an outer fold.")
    parser.add_argument("--days_per_year", type=int, default=41)
    parser.add_argument("--n_members", type=int, default=23,
                        help="Ensemble size; at least 17, which the rank histogram needs.")
    parser.add_argument("--depth", type=int, default=2,
                        help="Deepest encoder depth the data must support.")
    parser.add_argument("--land_fraction", type=float, default=0.64)
    parser.add_argument("--seed", type=int, default=20240101)

    model = parser.add_argument_group("the simulated weather")
    model.add_argument("--clim_min", type=float, default=3.0,
                       help="Lowest per-pixel climatological mean rain, mm.")
    model.add_argument("--clim_max", type=float, default=21.0,
                       help="Highest per-pixel climatological mean rain, mm.")
    model.add_argument("--forecast_skill", type=float, default=0.8,
                       help="Correlation rho between the forecast and the truth latent field.")
    model.add_argument("--member_spread", type=float, default=0.30,
                       help="Spread of the members about the forecast; below the "
                            "forecast's own error, so the ensemble is underdispersive.")
    model.add_argument("--wet_bias", type=float, default=1.25,
                       help="Multiplies every member, so the raw ensemble is too wet.")
    model.add_argument("--wet_fraction", type=float, default=0.63,
                       help="Rough fraction of land pixel-days with measurable rain.")
    model.add_argument("--gamma_shape", type=float, default=1.0,
                       help="Shape of the gamma draw; below 1 gives a heavier tail.")
    model.add_argument("--latent_scale", type=float, default=0.62,
                       help="Standard deviation of the spatial latent field.")
    model.add_argument("--synoptic_scale", type=float, default=0.45,
                       help="Standard deviation of the whole-domain daily term.")
    model.add_argument("--max_mean_rain", type=float, default=90.0,
                       help="Cap on the per-pixel expected rain rate, mm.")
    model.add_argument("--max_rain", type=float, default=800.0,
                       help="Cap on any single value, mm; a plausible daily maximum.")
    return parser


def smooth_noise(rng, shape, sigma, n=1):
    """n independent smooth Gaussian fields of unit variance."""
    fields = gaussian_filter(rng.standard_normal((n,) + shape),
                             sigma=(0,) + (sigma,) * len(shape), mode="nearest")
    std = fields.reshape(n, -1).std(axis=1).reshape((n,) + (1,) * len(shape))
    return fields / np.where(std > 0, std, 1.0)


def make_land_mask(rng, size, land_fraction):
    """A coherent landmass in the north-west and sea in the south-east.

    Built from a diagonal gradient plus a smooth random field, then thresholded
    at the quantile that gives the requested land fraction, so the coastline is
    irregular but the mask is a single connected region rather than speckle.
    """
    y, x = np.mgrid[0:size, 0:size]
    gradient = (y / (size - 1)) - (x / (size - 1))
    field = gradient + 0.55 * smooth_noise(rng, (size, size), sigma=size / 8)[0]
    return field >= np.quantile(field, 1.0 - land_fraction)


def make_constant_fields(rng, size, land):
    """Orography-like static predictors: a height field and its two gradients."""
    height = smooth_noise(rng, (size, size), sigma=size / 10)[0]
    height = np.clip(height - height.min(), 0, None)
    height = 3500.0 * (height / height.max()) * land          # sea level over the sea
    d_lat, d_lon = np.gradient(height)
    # The released X_constant.npy holds orography in metres and two fields two
    # orders of magnitude smaller; the scaling here matches that character.
    return np.stack([height, d_lat / 1000.0, d_lon / 1000.0], axis=-1).astype(np.float64)


def main():
    args = build_parser().parse_args()

    if args.size % 2 ** args.depth:
        raise SystemExit(f"--size {args.size} must be a multiple of "
                         f"{2 ** args.depth} for an encoder depth of {args.depth}")
    if args.n_members < 17:
        raise SystemExit("--n_members must be at least 17: verify_nested_cv.py draws "
                         "17 members without replacement for the rank histogram")
    if not 0.0 < args.forecast_skill < 1.0:
        raise SystemExit("--forecast_skill must lie strictly between 0 and 1")

    years = [int(y) for y in args.years.split(",")]
    size, n_days = args.size, len(years) * args.days_per_year
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.dest, exist_ok=True)

    land = make_land_mask(rng, size, args.land_fraction)
    constant = make_constant_fields(rng, size, land)

    # Per-pixel climatological mean rain, wettest towards the coast.
    clim = smooth_noise(rng, (size, size), sigma=size / 7)[0]
    clim = (clim - clim.min()) / (clim.max() - clim.min())
    clim = args.clim_min + (args.clim_max - args.clim_min) * clim

    # --- the latent fields, one per day ------------------------------------- #
    anomaly = smooth_noise(rng, (size, size), sigma=size / 6, n=n_days)
    independent = smooth_noise(rng, (size, size), sigma=size / 6, n=n_days)
    synoptic = rng.normal(0.0, args.synoptic_scale, size=(n_days, 1, 1))   # wet and dry days
    # A small offset per year, so the cross-validation folds are not exchangeable.
    year_labels = np.repeat(years, args.days_per_year)
    year_offset = dict(zip(years, rng.normal(0.0, 0.15, size=len(years))))
    offset = np.array([year_offset[y] for y in year_labels]).reshape(-1, 1, 1)

    z_truth = args.latent_scale * anomaly + synoptic + offset
    rho = args.forecast_skill
    z_forecast = rho * z_truth + np.sqrt(1.0 - rho ** 2) * independent

    # --- observations -------------------------------------------------------- #
    # Wet/dry is driven by the same latent field, so dry days are spatially
    # coherent rather than independent pixel by pixel.
    wet_logit = np.log(args.wet_fraction / (1.0 - args.wet_fraction))
    p_wet = 1.0 / (1.0 + np.exp(-(1.3 * z_truth + wet_logit)))
    shape = args.gamma_shape

    mean_truth = np.minimum(clim * np.exp(z_truth), args.max_mean_rain)
    Y = np.where(rng.random((n_days, size, size)) < p_wet,
                 rng.gamma(shape, mean_truth / shape), 0.0)
    Y = np.minimum(Y, args.max_rain).astype(np.float32)
    Y[:, ~land] = np.nan

    # --- ensemble members ---------------------------------------------------- #
    members = np.empty((n_days, size, size, args.n_members), dtype=np.float32)
    for m in range(args.n_members):
        z_member = z_forecast + rng.normal(0.0, args.member_spread, size=z_forecast.shape)
        p_member = 1.0 / (1.0 + np.exp(-(1.3 * z_member + wet_logit)))
        mean_member = np.minimum(args.wet_bias * clim * np.exp(z_member),
                                 args.wet_bias * args.max_mean_rain)
        members[..., m] = np.minimum(
            np.where(rng.random(z_member.shape) < p_member,
                     rng.gamma(shape, mean_member / shape), 0.0), args.max_rain)

    # The four predictor channels are the ensemble statistics, exactly as
    # preprocessing/ensemble_stats.py computes them from the real members.
    X = np.empty((n_days, size, size, 4), dtype=np.float32)
    X[..., 0] = members.min(axis=-1)
    X[..., 1] = members.mean(axis=-1)
    X[..., 2] = members.max(axis=-1)
    X[..., 3] = members.std(axis=-1)

    np.save(os.path.join(args.dest, "trainval_dow.npy"), year_labels.astype(np.int64))
    np.save(os.path.join(args.dest, "Y_trainval.npy"), Y)
    np.save(os.path.join(args.dest, "X_trainval.npy"), X)
    np.save(os.path.join(args.dest, "X_raw_trainval.npy"), members)
    np.save(os.path.join(args.dest, "X_constant.npy"), constant)

    for name in ("trainval_dow.npy", "Y_trainval.npy", "X_trainval.npy",
                 "X_raw_trainval.npy", "X_constant.npy"):
        array = np.load(os.path.join(args.dest, name), mmap_mode="r")
        print(f"  {name:22s} {str(array.shape):22s} {array.dtype} "
              f"({os.path.getsize(os.path.join(args.dest, name)) / 1e6:.1f} MB)")

    # --- a check that what came out is usable -------------------------------- #
    if not np.isfinite(Y).any():
        raise SystemExit("every observation is NaN")
    for year in years:
        if not np.isfinite(Y[year_labels == year]).all(axis=0).any():
            raise SystemExit(f"year {year} has no always-land grid point")

    obs_land = Y[np.isfinite(Y)]
    ens_mean_land = X[..., 1][np.isfinite(Y)]
    info = {
        "synthetic": True,
        "note": "Simulated data. No value here derives from NCMRWF, IMD or any "
                "other observed or forecast source.",
        "generator": "preprocessing/make_synthetic_data.py",
        "seed": args.seed,
        "grid": [size, size],
        "years": years,
        "days_per_year": args.days_per_year,
        "n_days": n_days,
        "n_members": args.n_members,
        "land_fraction": float(land.mean()),
        "land_pixel_days": int(np.isfinite(Y).sum()),
        "simulation": {"forecast_skill": args.forecast_skill,
                       "member_spread": args.member_spread,
                       "wet_bias": args.wet_bias,
                       "gamma_shape": args.gamma_shape,
                       "clim_range_mm": [args.clim_min, args.clim_max]},
        # Every statistic below is over land pixel-days only, which is what the
        # scores are computed over; including the NaN sea would dilute them.
        "rain_mm": {
            "observed_mean": float(obs_land.mean()),
            "observed_max": float(obs_land.max()),
            "observed_p99": float(np.percentile(obs_land, 99)),
            "observed_p99.9": float(np.percentile(obs_land, 99.9)),
            "ensemble_mean": float(ens_mean_land.mean()),
            "frequency_above": {str(t): float((obs_land > t).mean())
                                for t in (1, 10, 30, 60, 100)},
        },
    }
    with open(os.path.join(args.dest, "synthetic_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    print(f"\nland  {100 * info['land_fraction']:.1f}% of the grid, "
          f"{info['land_pixel_days']:,} land pixel-days")
    print(f"rain  observed mean {obs_land.mean():.2f} mm, max {obs_land.max():.1f} mm; "
          f"ensemble mean {ens_mean_land.mean():.2f} mm "
          f"(wet bias {args.wet_bias:g} by construction)")
    print("      base rate " + ", ".join(
        f"{t} mm {100 * info['rain_mm']['frequency_above'][str(t)]:.2f}%"
        for t in (1, 10, 30, 60, 100)))
    print(f"\nSynthetic data -> {args.dest}")


if __name__ == "__main__":
    main()
