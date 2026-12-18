# Postprocessing of Ensemble Rainfall Forecasts over India with Deep Learning

Code for the ML based post-processing of 24 h accumulated precipitation
forecasts from the NCMRWF global ensemble over India.

A U-Net predicts, at every grid point, the three parameters of a **censored
shifted gamma distribution** (CSGD). Hyperparameters are chosen by **nested year-wise
cross-validation** with Optuna, so that every reported score comes from a year
that took no part in choosing the model that forecasts it.

The repository contains the complete pipeline and the job scripts that produced
the results. However, the large arrays - predicted
parameter fields, trained weights and per-pixel-day CRPS - are not included.

The data folder contains sample data generated to allow the pipeline to run end-to end and 
carries no real data that were used in the experiment: `preprocessing/make_synthetic_data.py` simulates
inputs of the right shape from a seed, and `jobs/run_synthetic.sh` runs the
complete pipeline on them on a CPU. 

- [Method](#method)
- [Data](#data)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Quick start on the synthetic data](#quick-start-on-the-synthetic-data)
- [Running the pipeline](#running-the-pipeline)


## Method

**Model.** The U-Net of Groenquist et al. (2021): a 32-filter stem at full
resolution, then `depth` encoder stages with 64 and 128 filters, a matching
decoder with skip connections, and a final 3 x 3 convolution giving the three
parameter fields. The released configuration uses `depth = 2` and ordinary
(non-separable) convolutions.


## Data
The 23-member Day-1 ensemble precipitation forecasts from the NEPS-G system are available through the ECMWF
TIGGE archive: https://ecds.ecmwf.int/datasets/tigge-forecasts. The gridded rainfall observations from the India Meteorological Department
(IMD) are available at https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_Bin.html.

In this repository, synthetic ones of same real data configuration are generated into `data/synthetic/` ([below](#synthetic-data)).
They are expected in one directory,
given by `--data_dir` or by the environment variable `UNET_DATA_DIR`
(default: `./data`):

| File | Shape | Contents |
| ---- | ----- | -------- |
| `X_trainval.npy` | (N, H, W, 4) | ensemble minimum, mean, maximum, standard deviation (mm) |
| `Y_trainval.npy` | (N, H, W) | observed 24 h precipitation (mm); NaN at sea points |
| `trainval_dow.npy` | (N,) | the **year** of each day, which defines the folds |
| `X_constant.npy` | (H, W, 3) | static fields |
| `X_raw_trainval.npy` | (N, H, W, M) | raw ensemble members, needed for verification only |

`preprocessing/ensemble_stats.py` builds `X_trainval.npy` from the raw members:

```bash
python3 preprocessing/ensemble_stats.py <data>/X_raw_trainval.npy <data>/X_trainval.npy
```

## Repository layout

```
unet/
  pipeline.py           data loading, preprocessing, model, CRPS scoring (shared)
  nested_cv.py          stage 1: nested CV with Optuna, plus the final model per fold
  final_multiseed.py    stage 2: final models for several seeds, parameters averaged
utils/
  unet_india.py         U-Net, per-pixel scaling, CRPS losses, Keras wrappers
  scores.py             fair ensemble CRPS, CSGD cdf/quantile, Jolliffe-Primo tests
  maps.py               model grid and the CRPSS map
metrics/
  score_nested_cv.py    stage 3a: CRPS, CRPSS and maps, per year and pooled
  verify_nested_cv.py   stage 3b: ROC, reliability, Brier skill, rank histograms
preprocessing/
  ensemble_stats.py     raw ensemble members -> the four predictor fields
  make_synthetic_data.py  simulated inputs -> data/synthetic/, from a seed
jobs/
  env.sh                paths and modules, sourced by every job script
  job_nested_cv.sh      stage 1 as a six-task GPU array, one outer fold per task
  job_final_3seed.sh    stage 2 as a six-task GPU array
  job_postprocess.sh    stage 3, CPU only
  run_synthetic.sh      all three stages on data/synthetic/, no GPU and no SLURM
data/         the generated synthetic data; see data/synthetic/README.md

```

Every script is runnable on its own and documents its arguments with
`--help`; the job scripts show the settings that produced the released results.

## Installation

Python 3.9 with TensorFlow 2.8:

```bash
python3 -m venv tf_env39
source tf_env39/bin/activate
pip install -r requirements.txt
```

TensorFlow 2.8 needs CUDA 11.3 and cuDNN 8.2 for GPU training. Training was
done on one NVIDIA A100; the post-processing scripts need no GPU. On an HPC
system with environment modules, put the module commands in `jobs/env.sh`.

## Quick start on the synthetic/sample data

To check that the whole pipeline runs, with no input data at all and without a
GPU or SLURM:

```bash
cd jobs && ./run_synthetic.sh
```

That generates `data/synthetic/` if it is not already there, then runs all three
stages on it for all six outer folds, with a deliberately tiny search (3 trials,
2-3 epochs, 2 seeds), and writes the same files the real run writes, to
`output/synthetic_nested_cv/` and `output/synthetic_nested_cv_3seed/`:

```
output/synthetic_nested_cv/nested_cv_summary.csv            selected hyperparameters per fold
output/synthetic_nested_cv/outer_<T>/best_hyperparameters.json
output/synthetic_nested_cv_3seed/scoring/nested_scores.csv  CRPS and CRPSS per test year
output/plots/CRPSS_raw/CRPSS_*_synthetic_nested_cv_3seed_vs_raw.png
output/plots/pooled_2019_2024_synthetic_nested_cv_3seed/     ROC, reliability, rank histograms
```

**The numbers it prints are a smoke test, not results.** The data are simulated,
and two to three epochs on a 32 x 32 grid is nowhere near enough to train the
network. 

Settings may be overridden from the environment, and the quickest check that still exercises every stage is a
three-fold run:

```bash
cd jobs && YEARS=2019,2020,2021 N_TRIALS=1 EPOCH_CHOICES=1 SEEDS=42 ./run_synthetic.sh
```

Stage 1 is resumable, so a run interrupted part-way continues from its Optuna
journal when the script is run again, and folds that have finished are skipped.

On a shared HPC system, run it on a compute node rather than on a login node:

```bash
srun --account=<account> --qos=<qos> --cpus-per-task=4 --mem=16G \
     --time=01:00:00 --pty ./run_synthetic.sh
```

## Running the pipeline

With SLURM, from the `jobs/` directory:

```bash
sbatch job_nested_cv.sh                  # stage 1: six outer folds, two GPUs at a time
sbatch job_final_3seed.sh                # stage 2: three seeds per fold
sbatch job_postprocess.sh nested_cv_3seed  # stage 3: scores, maps, verification
```

Stage 1 is resumable: a fold stopped by the walltime continues from its Optuna
journal when the same array index is resubmitted, and a fold whose search has
already finished exits in seconds.

Equivalently, one fold at a time without SLURM:

```bash
export UNET_DATA_DIR=/path/to/data

cd unet
python3 nested_cv.py --outer_index 0 --log_inputs --loc_clim \
    --depths 2 --batch_sizes 8,16,32,64 --epoch_choices 10,15,20,30,40 --n_trials 30
python3 nested_cv.py --summary                     # once all six folds are done

python3 final_multiseed.py --outer_index 0 --seeds 42,43,44 --log_inputs --loc_clim

cd ../metrics
python3 score_nested_cv.py nested_cv_3seed
python3 verify_nested_cv.py nested_cv_3seed
```

`score_nested_cv.py` and `verify_nested_cv.py` check every path before writing
and refuse to write outside this repository; the input data are only read.


## Provenance and licence

This work started from the code released with *Distributional Regression U-Nets
for the Postprocessing of Precipitation Ensemble Forecasts* by R. Pic,
C. Dombry, P. Naveau and M. Taillardat
([arXiv:2407.02125](https://arxiv.org/abs/2407.02125)), which is MIT licensed
and which the `LICENSE` file reproduces. The U-Net, the CRPS losses and the
`NN_*_model` wrappers derive from that repository. Added here: the NCMRWF/IMD
India configuration on the 0.25° grid, the location-climatology and static
input channels, the per-pixel scaling of this domain, the numerical safeguards
in the losses (parameter clipping, NaN guards, masking of sea points), the
nested year-wise cross-validation with Optuna, the multi-seed final models and
the verification scripts.

References
- Pic, R., Dombry, C., Naveau, P. and Taillardat, M. (2024), arXiv:2407.02125.

## Acknowledgements

This work was supported by the HEavy Precipitation forecast Postprocessing for India with Machine Learning (HEPPI-ML) project under the Weather and Climate Science for Service Partnership (WCSSP) India programme, funded by the UK Government’s
International Science Partnerships Fund, with the UK Met Office as a delivery partner, and by the Natural Environment Research Council (NERC; grant no. NE/X014827/1) through the Bridge project. We thank the National Centre for Medium Range Weather Forecasting
(NCMRWF), India, for providing the NEPS-G ensemble rainfall forecasts. We also thank Romain Pic, Clément Dombry, Philippe Naveau,
and Maxime Taillardat for making their distributional regression U-Net code publicly available. We gratefully acknowledge the use of the
University of Birmingham’s BlueBEAR High Performance Computing (HPC) service for model training and evaluation.
