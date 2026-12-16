"""Verification scores used to assess the post-processed forecasts.

Everything here works on NumPy arrays and is independent of TensorFlow, so the
scoring scripts can run on CPU-only nodes.

  CRPS_fair      fair (ensemble-size corrected) CRPS of a raw ensemble
  cdf_csgd       CSGD cumulative distribution function
  quantile_csgd  CSGD quantile function, used to build a pseudo-ensemble
  JPZ_test       Jolliffe-Primo rank-histogram tests

The CSGD parameterisation matches utils/unet_india.py:

    k = exp(rho_k),  theta = exp(rho_theta),  delta = -k * theta * sigmoid(rho_delta)

and the distribution is the gamma(k, theta) shifted by delta and censored at 0.
rho_k and rho_theta are clipped to RHO_CLIP here exactly as the training loss
clips them, so the distribution that is scored is the one the model forecasts.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2, gamma

# Range the log-parameters are confined to, as in the CRPS losses of
# utils/unet_india.py. It bounds the gamma shape and scale to [0.007, 20].
RHO_CLIP = (-5.0, 3.0)


# ---------------------------------------------------------------------------- #
#                               ENSEMBLE CRPS                                  #
# ---------------------------------------------------------------------------- #

def CRPS_fair(ens_pred, Y_obs, verbose=True):
    """Fair CRPS of an ensemble forecast, per pixel-day.

    ens_pred  (T, H, W, M) ensemble members
    Y_obs     (T, H, W) observations, NaN at sea points
    returns   (T, H, W) scores, NaN wherever the observation or any member is NaN

        CRPS_fair = mean_m |x_m - y| - 1 / (2 M (M - 1)) * sum_i sum_j |x_i - x_j|

    An all-zero ensemble is a legitimate dry forecast and is kept.
    """
    valid_mask = ~np.isnan(Y_obs) & ~np.any(np.isnan(ens_pred), axis=-1)
    n_times, n_members = ens_pred.shape[0], ens_pred.shape[-1]

    CRPS = np.full(Y_obs.shape, np.nan, dtype=np.float32)
    for t in range(n_times):
        members, obs = ens_pred[t], Y_obs[t]
        mae = np.mean(np.abs(members - obs[..., np.newaxis]), axis=-1)
        spread = np.sum(np.abs(members[..., :, None] - members[..., None, :]), axis=(2, 3))
        spread /= 2 * n_members * (n_members - 1)
        CRPS[t][valid_mask[t]] = (mae - spread)[valid_mask[t]]

    if verbose:
        print(f"CRPS_fair: {n_members} members, {valid_mask.sum():,} valid pixel-days, "
              f"mean {np.nanmean(CRPS):.4f} mm", flush=True)
    return CRPS


# ---------------------------------------------------------------------------- #
#                            CSGD DISTRIBUTION                                 #
# ---------------------------------------------------------------------------- #

def _csgd_parameters(rho_k, rho_theta, rho_delta):
    k = np.exp(np.clip(rho_k, *RHO_CLIP))
    theta = np.exp(np.clip(rho_theta, *RHO_CLIP))
    delta = -k * theta / (1 + np.exp(-rho_delta))
    return k, theta, delta


def cdf_csgd(z, rho_k, rho_theta, rho_delta):
    """P(Y <= z) of the censored shifted gamma distribution."""
    k, theta, delta = _csgd_parameters(rho_k, rho_theta, rho_delta)
    return (z >= 0) * gamma.cdf(x=z, a=k, loc=delta, scale=theta)


def quantile_csgd(p, rho_k, rho_theta, rho_delta):
    """Quantile of level p, censored at zero."""
    k, theta, delta = _csgd_parameters(rho_k, rho_theta, rho_delta)
    q = gamma.ppf(q=p, a=k, loc=delta, scale=theta)
    return np.where(q <= 0, np.zeros_like(q), q)


# ---------------------------------------------------------------------------- #
#                         RANK-HISTOGRAM FLATNESS TEST                         #
# ---------------------------------------------------------------------------- #

def JPZ_test(rankhist):
    """Jolliffe-Primo tests of rank-histogram flatness (Jolliffe and Primo, 2008).

    rankhist  (J, n_cases) array of rank COUNTS, one column per case
    returns   a DataFrame with one row per case: the Pearson chi-squared
              statistic and p-value, and the linear, squared (U-shaped) and
              wave contrasts with their p-values.
    """
    n_i = np.asarray(rankhist, dtype=float)
    J, n_cases = n_i.shape
    N = np.sum(n_i, axis=0)

    i = np.tile(np.arange(1, J + 1)[..., np.newaxis], reps=[1, n_cases])
    n_th = np.tile((N / J)[np.newaxis, :], reps=[J, 1])
    x_i = (n_i - n_th) / np.sqrt(n_th)

    X2 = np.sum(np.square(x_i), axis=0)

    a = 2 * np.sqrt(3 / (J ** 3 - J))
    b = -(np.sqrt(3) * J + np.sqrt(3)) / np.sqrt(J * (J + 1) * (J - 1))
    X2_lin = np.sum(x_i * (a * i + b), axis=0) ** 2

    a = 6 * np.sqrt(5 / (J ** 5 - 5 * J ** 3 + 4 * J))
    b = -0.5 * (np.sqrt(5) * J ** 2 - np.sqrt(5)) / np.sqrt(
        (J - 2) * (J - 1) * J * (J + 1) * (J + 2))
    X2_u = np.sum(x_i * (a * (i - (J + 1) / 2) ** 2 + b), axis=0) ** 2

    X2_wave = np.sum(x_i * np.sin(2 * np.pi * (i / (J + 1))), axis=0) ** 2

    return pd.DataFrame({
        "X2": X2, "pearson": 1 - chi2.cdf(x=X2, df=J - 1),
        "X2_lin": X2_lin, "linear": 1 - chi2.cdf(x=X2_lin, df=J - 1),
        "X2_u": X2_u, "squared": 1 - chi2.cdf(x=X2_u, df=J - 1),
        "X2_wave": X2_wave, "wave": 1 - chi2.cdf(x=X2_wave, df=J - 1),
    })
