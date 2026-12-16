"""Final models for several random seeds, reusing the selected hyperparameters.

No new hyperparameter search is run. For an outer test year T this reads the
hyperparameters that nested_cv.py selected for that fold
(best_hyperparameters.json in --src_run), retrains the final model on the five
development years once per seed, and averages the predicted distribution
parameters over the seeds. Averaging the parameters and forming a single
distribution from the average, rather than averaging scores, is what the
published results report.

The preprocessing, the model and the scoring all come from pipeline.py, so the
inputs are identical to those of the search that chose the hyperparameters.

Outputs under --out_dir/<dst_run>/outer_<T>/:
    final_model/seeds/params_..._rep<s>.npy   parameters, one file per seed
    final_model/seeds/unet_..._rep<s>.h5      trained network, one per seed
    final_model/params_UNet_..._k<T>_test.npy the seed-averaged parameters
    final_model/test_dates_index_k<T>.npy     day indices of the test year
    final_summary.json                        per-seed and averaged test CRPS

One SLURM array task runs one outer fold.

    python3 final_multiseed.py --outer_index 0 --seeds 42,43,44 \
        --data_dir <data> --out_dir <out> --src_run nested_cv --dst_run nested_cv_3seed
"""

import argparse
import gc
import json
import os
import time

# pipeline must be imported before anything else touches TensorFlow.
import pipeline

import numpy as np
import tensorflow as tf


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    pipeline.add_config_arguments(parser)
    parser.add_argument("--out_dir", type=str,
                        default=os.path.join(pipeline.REPO_ROOT, "output"),
                        help="Parent of the run directories.")
    parser.add_argument("--src_run", type=str, default="nested_cv",
                        help="Run directory holding best_hyperparameters.json per fold.")
    parser.add_argument("--dst_run", type=str, default="nested_cv_3seed",
                        help="Run directory to write to; the source run is left untouched.")
    parser.add_argument("--seeds", type=str, default="42,43,44",
                        help="Comma-separated seeds, one final model per seed.")
    parser.add_argument("--train_seed", type=int, default=42,
                        help="Unused here; kept so that both training scripts take "
                             "the same arguments.")
    return parser


def main():
    args = build_parser().parse_args()
    print(args, flush=True)

    cfg = pipeline.config_from_args(args)
    years = pipeline.parse_years(args.years)
    seeds = [int(s) for s in args.seeds.split(",")]
    test_year = pipeline.resolve_outer_year(args, years)
    dev_years = [y for y in years if y != test_year]

    src_dir = os.path.join(args.out_dir, args.src_run, f"outer_{test_year}")
    with open(os.path.join(src_dir, "best_hyperparameters.json")) as f:
        selected = json.load(f)
    hp = selected["hp"]

    final_dir = os.path.join(args.out_dir, args.dst_run, f"outer_{test_year}", "final_model")
    os.makedirs(os.path.join(final_dir, "seeds"), exist_ok=True)

    print("=" * 70)
    print(f"FINAL MODELS | test year {test_year} | train on {dev_years} | seeds {seeds}")
    print(f"hyperparameters (from {args.src_run}, trial {selected['trial']}): {hp}")
    print(f"inner CV CRPS of that trial: {selected['inner_cv_crps']:.5f}")
    print("=" * 70, flush=True)

    pipeline.report_devices()

    year_labels = pipeline.load_year_labels(cfg)
    dev_idx = np.where(np.isin(year_labels, dev_years))[0]
    test_idx = np.where(year_labels == test_year)[0]
    assert test_year not in set(year_labels[dev_idx].tolist())

    X_dev, Y_dev = pipeline.load_days(cfg, dev_idx)
    X_test, Y_test = pipeline.load_days(cfg, test_idx)
    grid_shape = Y_dev.shape[1:]

    # Scalers and location climatology from the development years only.
    X_dev_s, X_test_s = pipeline.prepare_split(
        cfg, X_dev, X_test, Y_dev, pipeline.load_constant_fields(cfg))
    del X_dev, X_test
    gc.collect()
    print(f"inputs: {X_dev_s.shape[-1]} channels | train {X_dev_s.shape} "
          f"| test {X_test_s.shape}", flush=True)

    tag = pipeline.run_tag(cfg, hp)
    seed_params, seed_crps = [], []

    for seed in seeds:
        tf.keras.backend.clear_session()
        pipeline.set_seeds(seed)
        model = pipeline.build_model(cfg, hp, grid_shape)

        started = time.time()
        history = model.fit(X_dev_s, Y_dev, epochs=hp["epochs"],
                            batch_size=hp["batch_size"], verbose=cfg.verbose)
        assert len(history.history["loss"]) == hp["epochs"], "the fit must run every epoch"

        params = pipeline.predict_params(model, X_test_s, hp["batch_size"])
        np.save(os.path.join(final_dir, "seeds",
                             f"params_UNet_{tag}_k{test_year}_rep{seed}.npy"), params)
        model.NN.save(os.path.join(final_dir, "seeds",
                                   f"unet_{tag}_k{test_year}_rep{seed}.h5"))

        crps = pipeline.crps_pixelday(cfg, params, Y_test)
        seed_params.append(params)
        seed_crps.append(crps)
        print(f"  seed {seed}: test CRPS = {crps:.5f}  ({time.time() - started:.0f}s)",
              flush=True)

        del model
        gc.collect()

    # Average the distribution parameters, then score that single distribution.
    params_mean = np.nanmean(np.stack(seed_params), axis=0).astype(np.float32)
    params_path = os.path.join(final_dir, f"params_UNet_{tag}_k{test_year}_test.npy")
    np.save(params_path, params_mean)
    np.save(os.path.join(final_dir, f"test_dates_index_k{test_year}.npy"), test_idx)

    crps_mean_params = pipeline.crps_pixelday(cfg, params_mean, Y_test)
    print(f"\nper-seed CRPS       : {[round(c, 5) for c in seed_crps]} "
          f"(mean {np.mean(seed_crps):.5f})")
    print(f"seed-averaged CRPS  : {crps_mean_params:.5f}  -> gain "
          f"{np.mean(seed_crps) - crps_mean_params:+.5f} mm")
    print(f"params -> {params_path}", flush=True)

    summary_path = os.path.join(args.out_dir, args.dst_run,
                                f"outer_{test_year}", "final_summary.json")
    with open(summary_path, "w") as f:
        json.dump({"test_year": test_year,
                   "dev_years": dev_years,
                   "seeds": seeds,
                   "hp": hp,
                   "src_run": args.src_run,
                   "src_trial": selected["trial"],
                   "inner_cv_crps": selected["inner_cv_crps"],
                   "per_seed_test_crps": seed_crps,
                   "seed_mean_test_crps": float(np.mean(seed_crps)),
                   "outer_test_crps": crps_mean_params,
                   "params_file": params_path}, f, indent=2)
    print(f"summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
