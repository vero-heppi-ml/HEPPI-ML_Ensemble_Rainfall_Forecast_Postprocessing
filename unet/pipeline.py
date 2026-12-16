"""Shared pipeline for the distributional U-Net: data, preprocessing, model, CRPS.

Both training entry points import this module, so the inputs they build and the
scores they report are identical by construction:

    nested_cv.py         nested year-wise cross-validation with Optuna
    final_multiseed.py   final models for several seeds, reusing the selected
                         hyperparameters

Predictors (channel order, 9 channels in the released configuration)

    0-3  ensemble minimum, mean, maximum and standard deviation of 24 h
         accumulated precipitation, optionally log(1 + x) transformed
    4-6  static fields (X_constant.npy, e.g. orography), standardised spatially
    7-8  location climatology, with --loc_clim: the mean of log(1 + rain) and
         the frequency of rain above 1 mm at each grid point

Leakage control. Every statistic is fitted on the training days of the split
being prepared and only applied to the validation or test days: the per-pixel
scalers, and the location climatology. The static fields carry no time
information. A test year is therefore never seen before it is predicted.
"""

import dataclasses
import os
import random
import sys

import numpy as np
import tensorflow as tf

# The GPU must be put in memory-growth mode before anything allocates on it,
# and importing unet_india creates tensors, so this cannot move below it.
for _gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(_gpu, True)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(REPO_ROOT, "utils"))

import unet_india                                                   # noqa: E402
from tensorflow import keras                                        # noqa: E402

tf.keras.backend.set_floatx("float32")

DEFAULT_DATA_DIR = os.environ.get("UNET_DATA_DIR", os.path.join(REPO_ROOT, "data"))
DEFAULT_YEARS = "2019,2020,2021,2022,2023,2024"

N_ENSEMBLE_CHANNELS = 4      # min, mean, max, sd of the raw ensemble
N_STATIC_CHANNELS = 3        # X_constant.npy
N_LOC_CLIM_CHANNELS = 2      # mean log rain, wet-day frequency
WET_DAY_THRESHOLD = 1.0      # mm, for the wet-day frequency channel


# ---------------------------------------------------------------------------- #
#                               CONFIGURATION                                  #
# ---------------------------------------------------------------------------- #

@dataclasses.dataclass
class Config:
    """Settings that are fixed for a run and never tuned by the search."""

    data_dir: str = DEFAULT_DATA_DIR
    distrib: str = "csgd"             # "csgd" or "gtcnd"
    no_constant: bool = False         # drop the 3 static channels
    log_inputs: bool = False          # log(1 + x) on the 4 ensemble channels
    loc_clim: bool = False            # append the 2 location-climatology channels
    separable: bool = False           # depthwise-separable convolutions
    # Optional sigmoid weighting of heavy rainfall in the CSGD loss; the
    # released results use the unweighted score (apply_weighting=False).
    apply_weighting: bool = False
    weight_a: float = 3.0
    weight_b: float = 1.0
    weight_y0: float = 3.0
    weight_lam: float = 0.5
    verbose: int = 2

    @property
    def n_channels(self):
        return (N_ENSEMBLE_CHANNELS
                + (0 if self.no_constant else N_STATIC_CHANNELS)
                + (N_LOC_CLIM_CHANNELS if self.loc_clim else 0))


def add_config_arguments(parser):
    """Add the arguments shared by both training scripts."""
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR,
                        help="Input data, read only (default: $UNET_DATA_DIR or ./data).")
    parser.add_argument("--years", type=str, default=DEFAULT_YEARS,
                        help="Comma-separated years; each is held out once as the outer test year.")
    parser.add_argument("--outer_index", type=int, default=None,
                        help="0-based index into --years of the outer test year "
                             "(e.g. $SLURM_ARRAY_TASK_ID).")
    parser.add_argument("--outer_year", type=int, default=None,
                        help="Outer test year, as an alternative to --outer_index.")
    parser.add_argument("--distrib", type=str, choices=["gtcnd", "csgd"], default="csgd")
    parser.add_argument("--no_constant", action="store_true",
                        help="Drop the static fields from the predictors.")
    parser.add_argument("--log_inputs", action="store_true",
                        help="Apply log(1 + x) to the ensemble channels before standardisation.")
    parser.add_argument("--loc_clim", action="store_true",
                        help="Append the 2 location-climatology channels, fitted on "
                             "the training years of each split.")
    parser.add_argument("--separable", action="store_true",
                        help="Use depthwise-separable convolutions.")
    parser.add_argument("--apply_weighting", action="store_true",
                        help="Weight the CSGD loss towards heavy rainfall.")
    parser.add_argument("--weight_a", type=float, default=3.0)
    parser.add_argument("--weight_b", type=float, default=1.0)
    parser.add_argument("--weight_y0", type=float, default=3.0)
    parser.add_argument("--weight_lam", type=float, default=0.5)
    parser.add_argument("--verbose", type=int, choices=[0, 1, 2], default=2)
    return parser


def config_from_args(args):
    fields = {f.name for f in dataclasses.fields(Config)}
    return Config(**{k: v for k, v in vars(args).items() if k in fields})


def resolve_outer_year(args, years):
    """The outer test year named by --outer_year or --outer_index."""
    if args.outer_year is not None:
        if args.outer_year not in years:
            raise ValueError(f"--outer_year {args.outer_year} is not in --years {years}")
        return args.outer_year
    if args.outer_index is not None:
        return years[args.outer_index]
    raise ValueError("give --outer_index or --outer_year")


def parse_years(years):
    return [int(y) for y in years.split(",")]


# ---------------------------------------------------------------------------- #
#                            REPRODUCIBILITY, GPU                              #
# ---------------------------------------------------------------------------- #

def set_seeds(seed):
    """Seed Python, NumPy and TensorFlow (weight initialisation and shuffling)."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def report_devices():
    gpus = tf.config.list_physical_devices("GPU")
    print("GPUs visible to TensorFlow:", gpus, flush=True)
    if not gpus:
        print("WARNING: no GPU found, training will run on CPU.", flush=True)


# ---------------------------------------------------------------------------- #
#                                     DATA                                     #
# ---------------------------------------------------------------------------- #

def load_year_labels(cfg):
    """The year of every day in the data set (trainval_dow.npy, shape (N,))."""
    return np.load(os.path.join(cfg.data_dir, "trainval_dow.npy"))


def load_days(cfg, idx):
    """Predictors and observations for the days at the given indices."""
    X = np.load(os.path.join(cfg.data_dir, "X_trainval.npy"), mmap_mode="r")
    Y = np.load(os.path.join(cfg.data_dir, "Y_trainval.npy"), mmap_mode="r")
    return np.asarray(X[idx]), np.asarray(Y[idx])


def load_constant_fields(cfg):
    """The static predictor fields, standardised over space, or None."""
    if cfg.no_constant:
        return None
    fields = np.load(os.path.join(cfg.data_dir, "X_constant.npy"))
    return _standardise_spatially(fields)


def _standardise_spatially(constant_fields):
    """Standardise each static channel over the grid; non-finite cells become 0.

    These fields have no time dimension, so there is nothing to separate
    between training and test days.
    """
    scaled = np.array(constant_fields, dtype=np.float32, copy=True)
    for c in range(scaled.shape[-1]):
        field = scaled[..., c]
        valid = np.isfinite(field)
        std = np.std(field[valid]) if np.any(valid) else 0.0
        if std > 0:
            standardised = (field - np.mean(field[valid])) / std
            scaled[..., c] = np.where(valid, standardised, 0.0)
        else:
            scaled[..., c] = 0.0
    return scaled


# ---------------------------------------------------------------------------- #
#                                PREPROCESSING                                 #
# ---------------------------------------------------------------------------- #

def _clean_inputs(cfg, X):
    """Exact zeros -> 1e-5, NaN (sea) -> 0, then log(1 + x) if --log_inputs.

    X holds the ensemble channels only (mm, non-negative); the static and
    location-climatology fields are appended afterwards and never transformed
    here.
    """
    X = np.where(X == 0, 1e-5, X)
    X = np.nan_to_num(X)
    if cfg.log_inputs:
        X = np.log1p(X)
    return X


def _append_fields(X, fields):
    """Append the (H, W, C) fields to every day of X (N, H, W, C')."""
    return np.concatenate(
        [X, np.tile(fields[np.newaxis, ...], (X.shape[0], 1, 1, 1))], axis=-1)


def location_climatology(cfg, Y_fit):
    """Per-pixel observed climate from the TRAINING days of a split, (H, W, 2).

    Channel 0 is the mean of log(1 + rain) and channel 1 the frequency of rain
    above WET_DAY_THRESHOLD, each standardised over the land points, with sea
    points set to zero.

    Y_fit must contain the training days only, so that no validation or test
    day enters these channels.
    """
    if not cfg.loc_clim:
        return None
    land = np.isfinite(Y_fit).all(axis=0)
    Y_land = np.where(np.isfinite(Y_fit), Y_fit, 0.0)
    fields = np.stack([np.log1p(Y_land).mean(axis=0),
                       (Y_land > WET_DAY_THRESHOLD).mean(axis=0)], axis=-1)
    for c in range(fields.shape[-1]):
        values = fields[..., c][land]
        fields[..., c] = np.where(
            land, (fields[..., c] - values.mean()) / values.std(), 0.0)
    return fields.astype(np.float32)


def prepare_split(cfg, X_fit, X_apply, Y_fit, constant_fields):
    """Build the network inputs of one split.

    Cleans both halves, fits the per-pixel scalers and the location climatology
    on the fitting (training) half only, applies them to both, and appends the
    static fields.

    X_fit    predictors of the training days of this split
    X_apply  predictors of the validation or test days
    Y_fit    observations of the training days, for the location climatology
    returns  (X_fit, X_apply) as float32, ready for model.fit / model.predict
    """
    X_fit = _clean_inputs(cfg, np.array(X_fit, dtype=np.float32, copy=True))
    X_apply = _clean_inputs(cfg, np.array(X_apply, dtype=np.float32, copy=True))

    X_fit, X_apply = unet_india.rescale_data(X_fit, X_apply)

    if constant_fields is not None:
        X_fit = _append_fields(X_fit, constant_fields)
        X_apply = _append_fields(X_apply, constant_fields)

    loc_clim = location_climatology(cfg, Y_fit)
    if loc_clim is not None:
        X_fit = _append_fields(X_fit, loc_clim)
        X_apply = _append_fields(X_apply, loc_clim)

    if not X_fit.shape[-1] == cfg.n_channels == X_apply.shape[-1]:
        raise AssertionError(f"expected {cfg.n_channels} input channels, "
                             f"got {X_fit.shape[-1]} and {X_apply.shape[-1]}")
    return X_fit.astype(np.float32), X_apply.astype(np.float32)


# ---------------------------------------------------------------------------- #
#                                    MODEL                                     #
# ---------------------------------------------------------------------------- #

def make_loss(cfg):
    """The CRPS loss of the configured distribution, with the loss settings bound."""
    if cfg.distrib == "gtcnd":
        return unet_india.CRPS_gtcnd

    def CRPS_loss(rho_k, rho_theta, rho_delta, y, fit):
        return unet_india.CRPS_csgd(
            rho_k, rho_theta, rho_delta, y, fit=fit,
            apply_weighting=cfg.apply_weighting,
            a=cfg.weight_a, b=cfg.weight_b, y0=cfg.weight_y0, lam=cfg.weight_lam)

    return CRPS_loss


def build_model(cfg, hp, grid_shape):
    """Compile the U-Net for one set of hyperparameters.

    hp must provide learning_rate and depth; any other keys are ignored, so a
    hyperparameter file written by an earlier version of the search can be
    reused as it is.
    """
    unet = unet_india.UNet2D_Groenquist(
        grid_shape,
        num_params=3,
        in_channels=cfg.n_channels,
        filters_list=[2 ** (i + 6) for i in range(hp["depth"])],
        separable=cfg.separable,
    )
    model_class = (unet_india.NN_gtcnd_model if cfg.distrib == "gtcnd"
                   else unet_india.NN_csgd_model)
    model = model_class(NN=unet)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=hp["learning_rate"], clipnorm=1.0),
        loss=make_loss(cfg),
        run_eagerly=False,
    )
    return model


def run_tag(cfg, hp):
    """Short description of a configuration, used in output file names."""
    parts = [cfg.distrib, f"d{hp['depth']}", f"lr{hp['learning_rate']:.3g}",
             f"b{hp['batch_size']}", f"e{hp['epochs']}"]
    if cfg.separable:
        parts.append("sep")
    if cfg.no_constant:
        parts.append("noconst")
    if cfg.loc_clim:
        parts.append("locclim")
    return "_".join(parts)


# ---------------------------------------------------------------------------- #
#                                   SCORING                                    #
# ---------------------------------------------------------------------------- #

def crps_field(cfg, params, Y, chunk=64):
    """Per-pixel-day CRPS of a predicted parameter field, as a NumPy array.

    params  (N, H, W, 3) distribution parameters
    Y       (N, H, W) observations; sea points (NaN) score 0 and are masked by
            the caller or by crps_pixelday below.
    """
    crps_fn = (unet_india.CRPS_gtcnd if cfg.distrib == "gtcnd" else unet_india.CRPS_csgd)
    out = np.empty(Y.shape, dtype=np.float64)

    for i in range(0, len(Y), chunk):
        p = tf.constant(params[i:i + chunk], dtype=tf.float32)
        y = tf.constant(Y[i:i + chunk], dtype=tf.float32)
        a, b, c = tf.split(p, 3, axis=-1)
        if cfg.distrib == "csgd":
            crps = crps_fn(a, b, c, y, mean=False, fit=False,
                           apply_weighting=cfg.apply_weighting,
                           a=cfg.weight_a, b=cfg.weight_b,
                           y0=cfg.weight_y0, lam=cfg.weight_lam)
        else:
            crps = crps_fn(a, b, c, y, mean=False, fit=False)
        out[i:i + chunk] = crps.numpy()
    return out


def crps_pixelday(cfg, params, Y):
    """Mean CRPS over the valid (land) pixel-days of a forecast.

    This is the quantity reported in the paper and the one every inner fold is
    scored by. Keras's own val_loss is an unweighted mean over batches, so the
    short last batch of a year counts as much as a full one; that biases the
    score by an amount that depends on the batch size (about 0.08 mm at batch
    32 on this data set) and would make a comparison between batch sizes
    meaningless.
    """
    crps = crps_field(cfg, params, Y)
    valid = np.isfinite(Y)
    return float(np.sum(np.where(valid, crps, 0.0))) / max(int(valid.sum()), 1)


def predict_params(model, X, batch_size):
    return model.NN.predict(X, batch_size=batch_size, verbose=0)


def score_model(cfg, model, X, Y, batch_size):
    """Mean CRPS of a trained model over the valid pixel-days of (X, Y)."""
    return crps_pixelday(cfg, predict_params(model, X, batch_size), Y)


def save_loss_csv(path, train_loss, val_loss=None):
    """Write the per-epoch loss history as a CSV."""
    epochs = np.arange(1, len(train_loss) + 1)
    if val_loss is None:
        table, header, fmt = (np.column_stack((epochs, train_loss)),
                              "epoch,training_loss", ["%d", "%.8f"])
    else:
        table, header, fmt = (np.column_stack((epochs, train_loss, val_loss)),
                              "epoch,training_loss,validation_loss",
                              ["%d", "%.8f", "%.8f"])
    np.savetxt(path, table, delimiter=",", header=header, comments="", fmt=fmt)
