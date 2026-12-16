"""The model grid and the CRPSS map used in the paper.

The domain is the 128 x 128 regular latitude-longitude box over India on which
the NCMRWF ensemble and the IMD analyses are provided: 0.25 degree spacing from
6.5N, 66.5E. Arrays are stored as (time, lat, lon) with latitude increasing
northwards.
"""

import matplotlib
matplotlib.use("Agg")

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors

LAT0, LON0, GRID_STEP = 6.5, 66.5, 0.25

# CRPSS contour levels, symmetric about zero and finely spaced near it.
CRPSS_LEVELS = [-1.0, -0.5, -0.3, -0.2, -0.1, -0.025, -0.01,
                0.01, 0.025, 0.1, 0.2, 0.3, 0.5, 1.0]


def domain_grid(n_lat, n_lon):
    """Latitude and longitude centres of an (n_lat, n_lon) field on this domain."""
    return (LAT0 + GRID_STEP * np.arange(n_lat),
            LON0 + GRID_STEP * np.arange(n_lon))


def _fix_orientation(data, lats, lons):
    """Return data with latitude increasing north and longitude increasing east.

    The field is flipped only when the coordinate vector it is given is
    descending, so a correctly oriented field is never touched.
    """
    data, lats, lons = np.array(data), np.array(lats), np.array(lons)
    if data.shape != (len(lats), len(lons)):
        raise ValueError(f"field {data.shape} does not match the grid "
                         f"({len(lats)}, {len(lons)})")
    if lats[0] > lats[-1]:
        lats, data = lats[::-1], data[::-1, :]
    if lons[0] > lons[-1]:
        lons, data = lons[::-1], data[:, ::-1]
    return data, lats, lons


def plot_crpss_map(CRPS_mean, CRPS_ref_mean, lats, lons, path_save,
                   margin=0.025, alpha=0.95, title=None):
    """Map of CRPSS = 1 - CRPS_model / CRPS_reference, as a fraction (not %).

    CRPS_mean, CRPS_ref_mean  (n_lat, n_lon) time-mean CRPS of the model and of
                              the reference forecast; NaN over the sea.
    """
    CRPS_mean, lat_vec, lon_vec = _fix_orientation(CRPS_mean, lats, lons)
    CRPS_ref_mean, _, _ = _fix_orientation(CRPS_ref_mean, lats, lons)

    with np.errstate(divide="ignore", invalid="ignore"):
        crpss = 1 - CRPS_mean / CRPS_ref_mean

    fig = plt.figure(figsize=(10, 10))
    proj = ccrs.PlateCarree()
    ax = plt.axes(projection=proj)
    ax.set_xmargin(margin)
    ax.set_ymargin(margin)
    ax.set_extent([lon_vec.min(), lon_vec.max(), lat_vec.min(), lat_vec.max()], crs=proj)

    cmap = plt.get_cmap("RdBu")
    mesh = ax.pcolormesh(lon_vec, lat_vec, crpss, transform=proj, alpha=alpha, cmap=cmap,
                         norm=colors.BoundaryNorm(CRPSS_LEVELS, ncolors=cmap.N, clip=False),
                         shading="auto")
    ax.gridlines(crs=proj, draw_labels=True, linewidth=1.5, color="gray",
                 alpha=0.25, linestyle="--")
    if title:
        ax.set_title(title, fontsize=15)

    # Colour bar in its own axes, aligned with the map after it has been drawn.
    cax = fig.add_axes([0, 0, 0.1, 0.1])
    posn = ax.get_position()
    cax.set_position([posn.x0 + posn.width + 0.075, posn.y0, 0.04, posn.height])
    cbar = fig.colorbar(mesh, cax=cax, ticks=CRPSS_LEVELS, extend="both")
    cbar.ax.tick_params(labelsize=15)

    fig.savefig(path_save, bbox_inches="tight")
    plt.close(fig)
    print(f"  map -> {path_save} (mean CRPSS {np.nanmean(crpss):+.4f})", flush=True)
