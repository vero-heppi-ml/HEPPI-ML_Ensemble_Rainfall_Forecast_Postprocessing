"""Turn the raw NCMRWF ensemble into the four predictor fields used by the U-Net.

Input   X_raw_*.npy with shape (time, lat, lon, member), 24 h accumulated
        precipitation in mm
Output  X_*.npy with shape (time, lat, lon, 4), the ensemble minimum, mean,
        maximum and standard deviation, in that channel order

Members that are NaN are ignored at each grid point (nanmin, nanmean and so on),
so a grid point is NaN in the output only where every member is NaN.

    python3 ensemble_stats.py X_raw_trainval.npy X_trainval.npy
    python3 ensemble_stats.py X_raw_trainval.npy X_trainval.npy \
        --netcdf X_trainval.nc --reference reference_grid.nc
"""

import argparse

import numpy as np

STAT_NAMES = ["min", "mean", "max", "std"]
N_MEMBERS_EXPECTED = 23


def ensemble_stats(ensemble):
    """Per-pixel ensemble statistics of a (time, lat, lon, member) array."""
    stats = np.empty(ensemble.shape[:3] + (len(STAT_NAMES),), dtype=np.float32)
    stats[..., 0] = np.nanmin(ensemble, axis=-1)
    stats[..., 1] = np.nanmean(ensemble, axis=-1)
    stats[..., 2] = np.nanmax(ensemble, axis=-1)
    stats[..., 3] = np.nanstd(ensemble, axis=-1)
    return stats


def write_netcdf(stats, path, reference_nc):
    """Save the statistics as NetCDF, taking the coordinates from a reference file."""
    import xarray as xr

    with xr.open_dataset(reference_nc) as reference:
        lat = reference["lat"].values
        lon = reference["lon"].values
        time = reference["time"].values

    n_times, n_lat, n_lon, _ = stats.shape
    for name, expected, found in (("time", n_times, len(time)),
                                  ("latitude", n_lat, len(lat)),
                                  ("longitude", n_lon, len(lon))):
        if expected != found:
            raise ValueError(f"{name} mismatch: array has {expected}, "
                             f"reference NetCDF has {found}")

    array = xr.DataArray(
        stats,
        dims=["time", "lat", "lon", "stat"],
        coords={"time": time, "lat": lat, "lon": lon,
                "stat": np.arange(len(STAT_NAMES)),
                "stat_name": ("stat", STAT_NAMES)},
        name="ncmrwf_ensemble_stats",
        attrs={"description": "NCMRWF ensemble precipitation statistics: "
                              "minimum, mean, maximum and standard deviation",
               "units": "mm"},
    )
    array.to_netcdf(path)
    print(f"Saved NetCDF -> {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input_npy", help="Raw ensemble, (time, lat, lon, member).")
    parser.add_argument("output_npy", help="Where to write the (time, lat, lon, 4) statistics.")
    parser.add_argument("--netcdf", default=None,
                        help="Also write the statistics to this NetCDF file.")
    parser.add_argument("--reference", default=None,
                        help="NetCDF file supplying time, lat and lon for --netcdf.")
    parser.add_argument("--n_members", type=int, default=N_MEMBERS_EXPECTED,
                        help="Expected number of members; 0 accepts any number.")
    args = parser.parse_args()

    if args.netcdf and not args.reference:
        parser.error("--netcdf also needs --reference")

    ensemble = np.load(args.input_npy).astype("float32")
    if ensemble.ndim != 4:
        raise ValueError(f"expected a 4-D array (time, lat, lon, member), "
                         f"got shape {ensemble.shape}")
    n_members = ensemble.shape[-1]
    if args.n_members and n_members != args.n_members:
        raise ValueError(f"expected {args.n_members} members, found {n_members}")
    print(f"Loaded {args.input_npy} with shape {ensemble.shape}")

    stats = ensemble_stats(ensemble)
    np.save(args.output_npy, stats)
    print(f"Saved statistics {stats.shape} -> {args.output_npy}")
    for c, name in enumerate(STAT_NAMES):
        print(f"  {name:>4}: mean {np.nanmean(stats[..., c]):8.4f} mm, "
              f"max {np.nanmax(stats[..., c]):8.4f} mm")

    if args.netcdf:
        write_netcdf(stats, args.netcdf, args.reference)


if __name__ == "__main__":
    main()
