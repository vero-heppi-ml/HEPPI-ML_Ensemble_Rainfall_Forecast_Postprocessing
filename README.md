# Synthetic data

Simulated inputs, generated from a seed by
`preprocessing/make_synthetic_data.py`, so that the whole pipeline can be run
end to end from a fresh clone with no input data of any kind.

**Nothing here is real.** No observation, forecast, grid point or coastline in
this directory derives from NCMRWF, IMD or any other source. The grid is a
32 x 32 square of invented land and sea; it is not a place. The arrays are not
committed - they are regenerated from the seed - so the repository carries no
data at all.

**The scores obtained from it are not results.** They say nothing about how the
method performs on real forecasts, and with a tiny search (2-3 epochs) they say
little about the model either. Use this to check that the code runs, to see
what each stage writes, and to read the pipeline with concrete array shapes in
hand.

## Generating it

`jobs/run_synthetic.sh` does this automatically if the arrays are missing, or:

```bash
cd preprocessing && python3 make_synthetic_data.py
```

The seed is fixed, so the arrays are identical on every machine and
`synthetic_info.json`, which records the settings and the resulting statistics,
is reproduced byte for byte. `--help` lists what can be varied.

## What is simulated, and why

The generator reproduces only the properties the pipeline actually depends on:

| Property | Why the pipeline needs it |
| -------- | ------------------------- |
| A land/sea mask, sea NaN in the observations | exercises the masking of the loss and of every score |
| A smooth spatial climatology | gives the per-pixel scalers and the location-climatology channels something to remove |
| Zero-inflated, heavy-tailed daily rainfall | the CSGD has a point mass at zero and a long right tail to fit |
| Rain at every verification threshold | all of 1, 10, 30, 60 and 100 mm have a non-zero base rate, so ROC and reliability are defined |
| An ensemble that is skilful but wet-biased and underdispersive | leaves something for post-processing to correct, so the smoke test is slightly more informative than noise |

Rainfall is built from a latent field `z`, the rain rate being
`clim * exp(z)` for a per-pixel climatological mean `clim`. The truth and the
forecast share part of that field, which is where the forecast's skill comes
from:

```
z_truth    = latent_scale * anomaly_t + synoptic_t + year_offset
z_forecast = rho * z_truth + sqrt(1 - rho^2) * independent_t
z_member   = z_forecast + N(0, member_spread)
```

`rho` (`--forecast_skill`, 0.8) sets how much the ensemble knows.
`--member_spread` (0.30) is deliberately smaller than the forecast's own error,
so the ensemble is underdispersive, and `--wet_bias` (1.25) multiplies every
member, so it is systematically too wet. Values are capped at
`--max_rain` (800 mm), a plausible daily maximum.

## Shapes

The file names, shapes, dtypes and axis order are those of the real inputs, so
no script needs changing:

| File | Shape |
| ---- | ----- |
| `X_trainval.npy` | (246, 32, 32, 4) float32 |
| `Y_trainval.npy` | (246, 32, 32) float32, NaN at sea |
| `trainval_dow.npy` | (246,) int64, the year of each day |
| `X_constant.npy` | (32, 32, 3) float64 |
| `X_raw_trainval.npy` | (246, 32, 32, 23) float32 |

246 days, 41 in each of 2019-2024, so all six outer folds and all five inner
folds of each exist. 32 is a multiple of 4, so the released encoder depth of 2,
which halves the resolution twice, fits; a deeper encoder would need a larger
grid. The ensemble has 23 members, at least the 17 that the rank histogram in
`verify_nested_cv.py` draws without replacement.

## How close it is to the real thing

Over land pixel-days, against the real 32 x 32 crop these settings were tuned
towards:

| | Synthetic | Real crop |
| ---- | --------- | --------- |
| Mean observed rain | 9.64 mm | 10.05 mm |
| Maximum | 587 mm | 670 mm |
| 99th percentile | 104 mm | 102 mm |
| 99.9th percentile | 247 mm | 223 mm |
| Above 1 mm | 54.8% | 56.7% |
| Above 10 mm | 25.2% | 26.3% |
| Above 30 mm | 8.2% | 9.1% |
| Above 60 mm | 2.9% | 3.0% |
| Above 100 mm | 1.1% | 1.0% |
| Ensemble mean | 13.12 mm | 13.08 mm |
| Land fraction | 64.0% | 64.2% |

The marginal distribution is close. The spatial and temporal structure is not:
smooth Gaussian fields are not monsoon dynamics, there is no orography driving
the rainfall, and no day here is any real day.

## Running on it

```bash
cd jobs && ./run_synthetic.sh
```

All three stages, all six outer folds, on the CPU, with a deliberately tiny
search (3 trials, 2-3 epochs, 2 seeds) - about five minutes per fold on a
single core. It writes to `output/synthetic_nested_cv/` and
`output/synthetic_nested_cv_3seed/`, and everything it writes is git-ignored.
See the top of the script for the settings and for how to run it on an HPC
compute node rather than a login node.

## What to expect

One run with the default settings, on four CPU cores, took 20 minutes and gave
a pooled CRPSS against the raw ensemble of **+0.014** - a hair better than the
raw ensemble, with two of the six folds (2020 and 2023) slightly negative. The
Brier skill score against the raw ensemble is positive at every threshold
(+0.01 to +0.11, rising with the threshold), and the model's AUC overtakes the
raw ensemble's only above 30 mm.

That is a much weaker showing than the same code makes on the real 32 x 32 crop,
where the pooled CRPSS is about +0.11, and it is worth knowing why before
reading it as a bug:

- the simulated ensemble is drawn from the same gamma family the CSGD fits, so
  apart from the wet bias and the narrow spread there is little for the model to
  correct, whereas a real ensemble is wrong in many more ways;
- the per-year offset in the simulation is unknowable for a held-out year, so
  part of the error is irreducible by construction;
- with so little data the network starts overfitting the development years
  almost immediately.

**Training longer makes it worse, not better.** On fold 2021 at a fixed learning
rate of 3e-4, the test CRPS was 6.70 after 3 epochs, 7.18 after 15 and 7.61
after 40, against a raw ensemble at 6.96. If the numbers look poor, raising
`EPOCH_CHOICES` is the wrong lever.

The learning-rate range does matter, though: `run_synthetic.sh` caps it at 5e-4
rather than the 1e-3 of the real runs, because two or three epochs at a rate
near 1e-3 trains badly. Before that cap, fold 2021 scored a CRPSS of -0.71 and
the pooled figure was -0.09.

Your numbers will differ in any case: three randomly drawn trials per fold is a
noisy search, and cuDNN and BLAS make training non-deterministic between
machines.
