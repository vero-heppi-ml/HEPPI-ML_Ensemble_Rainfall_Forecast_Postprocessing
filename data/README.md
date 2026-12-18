# Synthetic data

Simulated inputs, generated from a seed by
`preprocessing/make_synthetic_data.py`, so that the whole pipeline can be run
end to end from a fresh clone with no input data of any kind. The arrays  are regenerated from the seed. 


## Generating it

`jobs/run_synthetic.sh` does this automatically if the arrays are missing, or:

```bash
cd preprocessing && python3 make_synthetic_data.py
```

The seed is fixed, so the arrays are identical on every machine and
`synthetic_info.json`, which records the settings and the resulting statistics,
is reproduced byte for byte. `--help` lists what can be varied.

The generator reproduces only the properties the pipeline actually depends on:

| Property | Why the pipeline needs it |
| -------- | ------------------------- |
| A land/sea mask, sea NaN in the observations | exercises the masking of the loss and of every score |
| A smooth spatial climatology | gives the per-pixel scalers and the location-climatology channels something to remove |
| Zero-inflated, heavy-tailed daily rainfall | the CSGD has a point mass at zero and a long right tail to fit |
| Rain at every verification threshold | all of 1, 10, 30, 60 and 100 mm have a non-zero base rate, so ROC and reliability are defined |
| An ensemble that is skilful but wet-biased and underdispersive | leaves something for post-processing to correct, so the smoke test is slightly more informative than noise |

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


