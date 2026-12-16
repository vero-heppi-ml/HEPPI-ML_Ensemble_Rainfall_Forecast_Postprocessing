"""U-Net architecture, per-pixel input scaling and distributional CRPS losses.

The network maps a stack of gridded predictors to three parameter fields, one
per grid point, which define a predictive distribution of 24 h accumulated
precipitation:

    CSGD   censored shifted gamma  (Scheuerer and Hamill, 2015)
           parameters rho_k, rho_theta, rho_delta
    GTCND  generalised truncated/censored normal (Jordan et al., 2019)
           parameters rho_L, mu, rho_sigma

Both losses are the closed-form CRPS of the corresponding distribution, and are
evaluated only where the observation is finite, so sea points (NaN in the
observations) never contribute to the loss or to the reported scores.

The CSGD losses accept an optional sigmoid weighting of high rainfall; the
results released with this repository were produced with it switched off
(apply_weighting=False), which is the default.
"""

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from keras import layers
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from tensorflow import keras

# Single source of truth for the clipping range, shared with the NumPy CSGD
# functions used for verification. Parameters that enter an exp() are clipped
# to it first, which bounds the gamma shape and scale to [exp(-5), exp(3)] =
# [0.007, 20] and removes the overflow that otherwise produces NaN gradients
# early in training.
from scores import RHO_CLIP

tfd = tfp.distributions

# Non-finite pixel scores are replaced by this value instead of NaN, so that a
# diverged fit shows up as a very large loss rather than as a silent NaN.
NAN_GUARD = 1e6


# ---------------------------------------------------------------------------- #
#                                 ARCHITECTURE                                 #
# ---------------------------------------------------------------------------- #

def ConvBatchRelu(x, filters=32, kernel_size=3, strides=1, padding="same",
                  activation="relu", separable=False):
    """Convolution -> batch normalisation -> activation."""
    conv = layers.SeparableConv2D if separable else layers.Conv2D
    x = conv(filters=filters, kernel_size=kernel_size, strides=strides, padding=padding)(x)
    x = layers.BatchNormalization()(x)
    return layers.Activation(activation)(x)


def UNet2D_Groenquist(img_size, num_params, in_channels, filters_list=(64, 128),
                      separable=True):
    """U-Net of Groenquist et al. (2021), returning num_params fields per pixel.

    img_size      (H, W) of the grid, unchanged by the network.
    filters_list  filter count of each encoder stage below the 32-filter stem;
                  its length is the encoder depth.
    separable     use depthwise-separable convolutions instead of full ones.
    """
    filters_list = list(filters_list)
    inputs = keras.Input(shape=tuple(img_size) + (in_channels,))

    # Stem at full resolution, kept for the last skip connection.
    skips = []
    x = ConvBatchRelu(inputs, filters=32, separable=separable)
    x = ConvBatchRelu(x, filters=32, separable=separable)
    skips.append(x)

    # Encoder: halve the resolution, then two convolutions per stage.
    for filters in filters_list:
        x = layers.MaxPool2D(pool_size=2)(x)
        x = ConvBatchRelu(x, filters=filters, separable=separable)
        x = ConvBatchRelu(x, filters=filters, separable=separable)
        if filters != filters_list[-1]:          # the bottleneck has no skip
            skips.append(x)

    # Decoder: two convolutions per stage, then upsample and concatenate.
    for stage, filters in enumerate(filters_list[::-1] + [32]):
        if stage != 0:
            x = layers.Concatenate(axis=-1)([x, skips[-stage]])
        x = ConvBatchRelu(x, filters=filters, separable=separable)
        x = ConvBatchRelu(x, filters=filters, separable=separable)
        if filters != 32:
            x = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(x)

    outputs = layers.Conv2D(num_params, (3, 3), activation=None, padding="same")(x)
    return keras.Model(inputs, outputs)


# ---------------------------------------------------------------------------- #
#                              INPUT NORMALISATION                             #
# ---------------------------------------------------------------------------- #

def rescale_data(X_train, X_test, kind="standard", return_scalers=False):
    """Standardise each (pixel, channel) separately over the training days.

    X_train, X_test have shape (N, H, W, C). Reshaping to (N, H*W, C) lets
    scikit-learn fit one mean and standard deviation per grid point and channel,
    using the training days only; X_test is then transformed with those same
    statistics. Removing the local climatology in this way leaves the temporal
    anomaly as the signal the network has to work with, which is appropriate
    over a domain as heterogeneous as India.

    Both arrays are modified in place, so pass copies if the originals are
    still needed.
    """
    n_train, d1, d2, n_channels = X_train.shape
    X_train = X_train.reshape((n_train, d1 * d2, n_channels))
    X_test = X_test.reshape((X_test.shape[0], d1 * d2, n_channels))

    scalers = {}
    for c in range(n_channels):
        if kind == "standard":
            scalers[c] = StandardScaler()
        elif kind == "minmax":
            scalers[c] = MinMaxScaler()
        else:
            raise ValueError(f"unknown scaler '{kind}'")
        X_train[:, :, c] = scalers[c].fit_transform(X_train[:, :, c])
        X_test[:, :, c] = scalers[c].transform(X_test[:, :, c])

    X_train = X_train.reshape((n_train, d1, d2, n_channels))
    X_test = X_test.reshape((-1, d1, d2, n_channels))
    if return_scalers:
        return X_train, X_test, scalers
    return X_train, X_test


# ---------------------------------------------------------------------------- #
#                                SCORING RULES                                 #
# ---------------------------------------------------------------------------- #

_normal_dist = tfd.Normal(loc=0.0, scale=1.0)
_frac_sqrt_pi = 1 / np.sqrt(np.pi)
_sqrt_2 = np.sqrt(2.0)


def _reduce(CRPS, valid_mask, fit, mean, eps):
    """Guard against non-finite scores, mask the sea, then reduce.

    fit=True   mean over the valid pixel-days of the batch (the training loss)
    mean=True  mean over the sample axis, giving one value per grid point
    otherwise  the unreduced (N, H, W) field of pixel-day scores
    """
    CRPS = tf.where(tf.math.is_nan(CRPS) | tf.math.is_inf(CRPS),
                    tf.ones_like(CRPS) * NAN_GUARD, CRPS)
    CRPS = tf.where(valid_mask, CRPS, tf.zeros_like(CRPS))

    if fit:
        n_valid = tf.reduce_sum(tf.cast(valid_mask, CRPS.dtype))
        return tf.reduce_sum(CRPS) / (n_valid + eps)
    if mean:
        return tf.reduce_mean(CRPS, axis=0)
    return CRPS


@tf.function
def CRPS_gtcnd(rho_L, mu, rho_sigma, y, mean=True, eps=1e-12, fit=True):
    """CRPS of the generalised truncated/censored normal distribution.

    rho_L     logit of the point mass at zero, L = sigmoid(rho_L)
    mu        location of the underlying normal
    rho_sigma log scale, sigma = exp(clip(rho_sigma))
    y         observations (N, H, W) or (N, H, W, 1); NaN marks sea points
    """
    if y.shape.rank == 3:
        y = y[..., None]
    y = tf.squeeze(y, axis=-1)                      # explicit axis: batches of 1
    valid_mask = ~tf.math.is_nan(y)                 # before the NaNs are zeroed
    y = tf.where(valid_mask, y, tf.zeros_like(y))

    L = tf.math.sigmoid(tf.squeeze(rho_L, axis=-1))
    mu = tf.squeeze(mu, axis=-1)
    sigma = tf.math.exp(tf.clip_by_value(tf.squeeze(rho_sigma, axis=-1), *RHO_CLIP))

    z = tf.where(y <= 0.0, tf.zeros_like(y), y)
    w = (z - mu + eps) / (sigma + eps)
    cdf_l = _normal_dist.cdf((-mu + eps) / (sigma + eps))
    cdf_w = _normal_dist.cdf(w)
    pdf_l = tf.exp(_normal_dist.log_prob((-mu + eps) / (sigma + eps)))
    pdf_w = tf.exp(_normal_dist.log_prob(w))

    T1 = (1 - L + eps) / (1 - cdf_l + eps)
    CRPS = sigma * (
        tf.abs((y - z + eps) / (sigma + eps))
        + (mu + eps) / (sigma + eps) * tf.square(L)
        + T1 * w * (2 * cdf_w - (1 - 2 * L + cdf_l + eps) / (1 - L + eps))
        + T1 * 2 * (pdf_w - pdf_l * L)
        - tf.square(T1) * _frac_sqrt_pi
        * (1 - _normal_dist.cdf((-mu + eps) * _sqrt_2 / (sigma + eps)))
    )
    return _reduce(CRPS, valid_mask, fit, mean, eps)


@tf.function
def CRPS_csgd(rho_k, rho_theta, rho_delta, y, mean=True, eps=1e-12, fit=True,
              apply_weighting=False, a=0.0, b=1.0, y0=3.0, lam=0.5):
    """CRPS of the censored shifted gamma distribution.

    rho_k, rho_theta  log shape and log scale, clipped before exp()
    rho_delta         shift, delta = -k * theta * sigmoid(rho_delta) <= 0
    y                 observations (N, H, W); NaN marks sea points

    With apply_weighting=True the pixel scores are blended with a version
    weighted by W(y) = 1 + a * sigmoid(b * (y - y0)), normalised to mean one
    over the valid pixels and clipped to [0.5, 5]; lam sets the blend. This
    emphasises heavy rainfall without discarding dry days. The released results
    use the unweighted score.
    """
    rho_k = tf.clip_by_value(rho_k, *RHO_CLIP)
    rho_theta = tf.clip_by_value(rho_theta, *RHO_CLIP)

    k = tf.exp(tf.squeeze(rho_k, axis=-1)) + eps
    theta = tf.exp(tf.squeeze(rho_theta, axis=-1)) + eps
    delta = -k * theta * tf.math.sigmoid(tf.squeeze(rho_delta, axis=-1))

    valid_mask = ~tf.math.is_nan(y)
    y_masked = tf.where(valid_mask, y, tf.zeros_like(y))

    gamma_k = tfd.Gamma(concentration=k, rate=tf.ones_like(k))
    gamma_kp1 = tfd.Gamma(concentration=k + 1.0, rate=tf.ones_like(k))
    gamma_2k = tfd.Gamma(concentration=2.0 * k, rate=tf.ones_like(k))

    c_tilde = -(delta + eps) / (theta + eps)
    y_tilde = (y_masked - delta + eps) / (theta + eps)

    cdf_k_y = gamma_k.cdf(y_tilde)
    cdf_k_c = gamma_k.cdf(c_tilde)
    cdf_kp1_y = gamma_kp1.cdf(y_tilde)
    cdf_kp1_c = gamma_kp1.cdf(c_tilde)
    cdf_2k_2c = gamma_2k.cdf(2.0 * c_tilde)

    beta = (tf.math.exp(tf.math.lgamma(tf.ones_like(k) / 2.0))
            * tf.math.exp(tf.math.lgamma(k + 0.5))
            / tf.math.exp(tf.math.lgamma(k + 1.0)))

    CRPS = theta * (
        y_tilde * (2.0 * cdf_k_y - 1.0)
        - c_tilde * tf.square(cdf_k_c)
        + k * (1.0 + 2.0 * cdf_k_c * cdf_kp1_c - tf.square(cdf_k_c) - 2.0 * cdf_kp1_y)
        - k / np.pi * beta * (1.0 - cdf_2k_2c)
    )

    if apply_weighting:
        weights = 1.0 + a * tf.math.sigmoid(b * (y_masked - y0))
        weights = tf.where(valid_mask, weights, tf.zeros_like(weights))
        mean_w = (tf.reduce_sum(weights)
                  / (tf.reduce_sum(tf.cast(valid_mask, tf.float32)) + eps))
        weights = tf.clip_by_value(weights / (mean_w + eps), 0.5, 5.0)
        CRPS = (1 - lam) * CRPS + lam * CRPS * weights

    return _reduce(CRPS, valid_mask, fit, mean, eps)


# ---------------------------------------------------------------------------- #
#                            KERAS MODEL WRAPPERS                              #
# ---------------------------------------------------------------------------- #

class _NN_distribution_model(keras.Model):
    """Trains a network whose three output fields parameterise a distribution.

    Subclasses give PARAM_NAMES, the keyword names of the three parameters in
    the matching CRPS function, which model.compile(loss=...) receives.
    """

    PARAM_NAMES = ()

    def __init__(self, NN, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.NN = NN
        self.loss_tracker = keras.metrics.Mean(name="loss")

    @property
    def metrics(self):
        return [self.loss_tracker]

    @tf.function
    def call(self, X):
        return self.NN(X)

    def _loss(self, X, Y):
        params = tf.split(self.NN(X), num_or_size_splits=3, axis=-1)
        return self.loss(**dict(zip(self.PARAM_NAMES, params)), y=Y, fit=True)

    def train_step(self, data):
        X, Y = data
        with tf.GradientTape() as tape:
            loss = self._loss(X, Y)
        gradients = tape.gradient(loss, self.NN.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.NN.trainable_variables))
        self.loss_tracker.update_state(loss)
        return {"loss": self.loss_tracker.result()}

    def test_step(self, data):
        X, Y = data
        self.loss_tracker.update_state(self._loss(X, Y))
        return {"loss": self.loss_tracker.result()}


class NN_csgd_model(_NN_distribution_model):
    PARAM_NAMES = ("rho_k", "rho_theta", "rho_delta")


class NN_gtcnd_model(_NN_distribution_model):
    PARAM_NAMES = ("rho_L", "mu", "rho_sigma")
