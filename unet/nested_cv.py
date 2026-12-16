"""Nested year-wise cross-validation with Optuna (TPE sampler and median pruning).

Outer loop  leave-one-year-out: one complete year is the outer test fold.
Inner loop  leave-one-year-out over the remaining (development) years only.
            Optuna selects the hyperparameters, the number of training epochs
            among them, on the mean inner-validation CRPS at the final epoch.
            A median pruner may stop an unpromising trial between inner folds.

There is no early stopping: every inner fit that is not pruned runs for exactly
the number of epochs the trial proposes, and the final refit runs for exactly
the selected number of epochs.

The outer test year is not loaded until the search has finished. It therefore
influences neither the scalers, the validation loss, the pruning nor the choice
of hyperparameters: the final model is trained on all development years and
only its last-epoch state is applied to the test year.

One SLURM array task runs one outer fold (--outer_index). Each study is kept in
an Optuna journal file, so a task stopped by the walltime resumes where it left
off when the same array index is resubmitted.

    python3 nested_cv.py --outer_index 0 --data_dir <data> --out_dir <out>
    python3 nested_cv.py --summary --out_dir <out>
"""

import argparse
import gc
import json
import os
import time

# pipeline must be imported before anything else touches TensorFlow: it puts
# the GPU in memory-growth mode before the first tensor is created.
import pipeline

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import optuna
import tensorflow as tf
from optuna.trial import TrialState
from tensorflow import keras


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    pipeline.add_config_arguments(parser)

    parser.add_argument("--out_dir", type=str,
                        default=os.path.join(pipeline.REPO_ROOT, "output", "nested_cv"),
                        help="Where the per-fold results are written.")
    parser.add_argument("--summary", action="store_true",
                        help="Collect the finished folds into nested_cv_summary.csv and exit.")
    parser.add_argument("--save_freq", type=int, default=0,
                        help="Also save the final model every N epochs (0 = final epoch only).")

    search = parser.add_argument_group("hyperparameter search")
    search.add_argument("--n_trials", type=int, default=30,
                        help="Finished (complete or pruned) trials per outer fold.")
    search.add_argument("--max_failed_trials", type=int, default=10,
                        help="Abandon the search after this many failed trials (e.g. GPU OOM).")
    search.add_argument("--timeout_hours", type=float, default=40.0,
                        help="Start no new trial after this many hours; the job is resumable.")
    search.add_argument("--sampler_seed", type=int, default=42,
                        help="TPE seed; the test year is added to it, so folds differ.")
    search.add_argument("--tpe_startup_trials", type=int, default=10,
                        help="Random trials before the TPE surrogate takes over.")
    search.add_argument("--train_seed", type=int, default=42,
                        help="Weight initialisation and shuffling; identical across trials.")
    search.add_argument("--pruner", type=str, choices=["median", "none"], default="median")
    search.add_argument("--pruner_startup_trials", type=int, default=5,
                        help="No pruning until this many trials have finished.")
    search.add_argument("--pruner_warmup_folds", type=int, default=0,
                        help="No pruning until this many inner folds of a trial have finished.")

    space = parser.add_argument_group("search space (one value fixes a parameter)")
    space.add_argument("--lr_min", type=float, default=3e-5)
    space.add_argument("--lr_max", type=float, default=1e-3)
    space.add_argument("--batch_sizes", type=str, default="8,16,32,64")
    space.add_argument("--depths", type=str, default="2",
                        help="Encoder depth; 64 filters are doubled per extra level.")
    space.add_argument("--epoch_choices", type=str, default="10,15,20,30,40")
    return parser


# A diverged fit shows up as a loss near the 1e6 NaN guard of the CRPS
# functions rather than as NaN, so it is detected by a threshold.
DIVERGED_LOSS = 1e5


def _suggest(trial, space):
    """One point of the search space; a single-valued axis is not searched."""
    hp = {"learning_rate": trial.suggest_float("learning_rate", space["lr_min"],
                                               space["lr_max"], log=True)}
    for name, choices in (("batch_size", space["batch_sizes"]),
                          ("depth", space["depths"]),
                          ("epochs", space["epoch_choices"])):
        hp[name] = (trial.suggest_categorical(name, choices) if len(choices) > 1
                    else choices[0])
    trial.set_user_attr("hp", hp)
    return hp


def _make_storage(path):
    """Journal-file storage, which makes a study resumable after a walltime kill."""
    try:                                                     # optuna >= 4
        from optuna.storages.journal import JournalFileBackend
    except ImportError:                                      # optuna 3.x
        from optuna.storages import JournalFileStorage as JournalFileBackend
    return optuna.storages.JournalStorage(JournalFileBackend(path))


def _make_pruner(args):
    if args.pruner == "none":
        return optuna.pruners.NopPruner()
    return optuna.pruners.MedianPruner(n_startup_trials=args.pruner_startup_trials,
                                       n_warmup_steps=args.pruner_warmup_folds,
                                       interval_steps=1)


class DivergenceCallback(keras.callbacks.Callback):
    """Stops a fit whose loss has diverged. The only form of stopping used."""

    def __init__(self):
        super().__init__()
        self.diverged_epoch = None

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        for key in ("loss", "val_loss"):
            value = logs.get(key)
            if value is None or not np.isfinite(value) or value >= DIVERGED_LOSS:
                self.diverged_epoch = epoch + 1
                self.model.stop_training = True
                return


# ---------------------------------------------------------------------------- #
#                                  OUTER FOLD                                  #
# ---------------------------------------------------------------------------- #

def run_outer_fold(cfg, args, years, test_year):
    dev_years = [y for y in years if y != test_year]
    out_dir = os.path.join(args.out_dir, f"outer_{test_year}")
    trials_dir = os.path.join(out_dir, "trials")
    os.makedirs(trials_dir, exist_ok=True)

    print("=" * 70)
    print(f"OUTER FOLD: test year = {test_year} | development years = {dev_years}")
    print("=" * 70, flush=True)

    # Load the development years only. The test year is read further down, once
    # the search has finished.
    year_labels = pipeline.load_year_labels(cfg)
    dev_idx = np.where(np.isin(year_labels, dev_years))[0]
    X_dev, Y_dev = pipeline.load_days(cfg, dev_idx)
    year_dev = year_labels[dev_idx]
    assert test_year not in set(year_dev.tolist())

    grid_shape = Y_dev.shape[1:]
    constant_fields = pipeline.load_constant_fields(cfg)

    inner_folds = []
    for val_year in dev_years:
        train = np.where(year_dev != val_year)[0]
        val = np.where(year_dev == val_year)[0]
        assert len(train) > 0 and len(val) > 0
        inner_folds.append((val_year, train, val))
        print(f"  inner fold: validate {val_year} ({len(val)} days) | "
              f"train {sorted(set(year_dev[train].tolist()))} ({len(train)} days)", flush=True)

    # The inner folds are preprocessed once and reused by every trial; the
    # scalers of each fold are fitted on its own training years.
    prepared_folds = [
        (val_year,) + pipeline.prepare_split(cfg, X_dev[train], X_dev[val],
                                             Y_dev[train], constant_fields)
        + (Y_dev[train], Y_dev[val])
        for val_year, train, val in inner_folds
    ]
    print(f"inputs: {cfg.n_channels} channels on a {grid_shape[0]} x {grid_shape[1]} grid",
          flush=True)

    space = {"lr_min": args.lr_min, "lr_max": args.lr_max,
             "batch_sizes": [int(b) for b in args.batch_sizes.split(",")],
             "depths": [int(d) for d in args.depths.split(",")],
             "epoch_choices": [int(e) for e in args.epoch_choices.split(",")]}

    def objective(trial):
        """Mean final-epoch inner-validation CRPS of one hyperparameter set."""
        hp = _suggest(trial, space)
        print(f"\n--- outer {test_year} | trial {trial.number} | {hp}", flush=True)
        trial_dir = os.path.join(trials_dir, f"trial_{trial.number:04d}")
        os.makedirs(trial_dir, exist_ok=True)
        with open(os.path.join(trial_dir, "hyperparameters.json"), "w") as f:
            json.dump(hp, f, indent=2)

        fold_scores = []
        for fold, (val_year, X_tr, X_va, Y_tr, Y_va) in enumerate(prepared_folds):
            tf.keras.backend.clear_session()
            pipeline.set_seeds(args.train_seed + fold)

            model = pipeline.build_model(cfg, hp, grid_shape)
            diverged = DivergenceCallback()

            started = time.time()
            history = model.fit(X_tr, Y_tr, validation_data=(X_va, Y_va),
                                epochs=hp["epochs"], batch_size=hp["batch_size"],
                                verbose=cfg.verbose, callbacks=[diverged])
            pipeline.save_loss_csv(os.path.join(trial_dir, f"inner_val{val_year}_loss.csv"),
                                   history.history["loss"], history.history["val_loss"])

            if diverged.diverged_epoch is not None:
                del model
                gc.collect()
                trial.set_user_attr("stopped_reason",
                                    f"diverged at inner {val_year}, epoch {diverged.diverged_epoch}")
                print(f"    diverged at inner fold {val_year}, "
                      f"epoch {diverged.diverged_epoch} -> pruned", flush=True)
                raise optuna.TrialPruned()

            assert len(history.history["val_loss"]) == hp["epochs"], \
                "the fit must run every epoch (no early stopping)"

            score = pipeline.score_model(cfg, model, X_va, Y_va, hp["batch_size"])
            del model
            gc.collect()

            fold_scores.append(score)
            trial.set_user_attr(f"val_crps_final_{val_year}", score)
            trial.set_user_attr(f"keras_val_loss_{val_year}",
                                float(history.history["val_loss"][-1]))   # diagnostic only
            print(f"    inner val {val_year}: final-epoch CRPS = {score:.5f} "
                  f"({time.time() - started:.0f}s)", flush=True)

            # Prune on this fold's final-epoch CRPS, the quantity the objective
            # averages. Comparing trials at a fixed epoch would be unfair once
            # the number of epochs is itself tuned.
            trial.report(score, fold)
            if fold < len(prepared_folds) - 1 and trial.should_prune():
                trial.set_user_attr("stopped_reason", f"pruned after inner fold {val_year}")
                print(f"    pruned after inner fold {val_year}", flush=True)
                raise optuna.TrialPruned()

        return float(np.mean(fold_scores))

    # --- the study, resumable through its journal file ---------------------- #
    study = optuna.create_study(
        study_name=f"nested_cv_outer_{test_year}",
        storage=_make_storage(os.path.join(out_dir, "optuna_journal.log")),
        sampler=optuna.samplers.TPESampler(seed=args.sampler_seed + test_year,
                                           n_startup_trials=args.tpe_startup_trials),
        pruner=_make_pruner(args),
        direction="minimize",
        load_if_exists=True,
    )

    # Trials left RUNNING by a job that hit its walltime are marked as failed.
    for trial in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        print(f"Marking interrupted trial {trial.number} as FAIL", flush=True)
        study.tell(trial.number, state=TrialState.FAIL)

    def n_done():
        return len(study.get_trials(deepcopy=False,
                                    states=(TrialState.COMPLETE, TrialState.PRUNED)))

    def n_failed():
        return len(study.get_trials(deepcopy=False, states=(TrialState.FAIL,)))

    def stop_when_finished(study_, trial_):
        if n_done() >= args.n_trials or n_failed() >= args.max_failed_trials:
            study_.stop()

    started = time.time()
    if n_done() < args.n_trials and n_failed() < args.max_failed_trials:
        study.optimize(
            objective,
            n_trials=args.n_trials + args.max_failed_trials,   # bound; the callback stops it
            timeout=args.timeout_hours * 3600.0,
            callbacks=[stop_when_finished],
            catch=(tf.errors.ResourceExhaustedError,),
            gc_after_trial=True,
        )

    study.trials_dataframe().to_csv(os.path.join(out_dir, "optuna_trials.csv"), index=False)

    if n_done() < args.n_trials and n_failed() < args.max_failed_trials:
        print(f"\nSearch incomplete for outer {test_year}: {n_done()}/{args.n_trials} trials "
              f"after {(time.time() - started) / 3600:.1f} h. Resubmit to continue.", flush=True)
        return
    if not study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)):
        raise RuntimeError(f"no completed trial for outer {test_year}")

    best = study.best_trial
    best_hp = best.user_attrs["hp"]
    print(f"\nBest trial {best.number}: inner CV CRPS = {best.value:.5f} | {best_hp}", flush=True)
    with open(os.path.join(out_dir, "best_hyperparameters.json"), "w") as f:
        json.dump({"trial": best.number, "inner_cv_crps": best.value, "hp": best_hp,
                   "inner_scores": {k: v for k, v in best.user_attrs.items()
                                    if k.startswith("val_crps_final_")}}, f, indent=2)

    summary_path = os.path.join(out_dir, "final_summary.json")
    if os.path.exists(summary_path):
        print(f"Final model for this fold already done ({summary_path}).", flush=True)
        return

    del prepared_folds[:]
    gc.collect()

    _train_final_model(cfg, args, study, best, best_hp, test_year, dev_years,
                       year_labels, X_dev, Y_dev, constant_fields, grid_shape,
                       out_dir, summary_path)


def _train_final_model(cfg, args, study, best, best_hp, test_year, dev_years,
                       year_labels, X_dev, Y_dev, constant_fields, grid_shape,
                       out_dir, summary_path):
    """Refit on every development year, then predict the outer test year once."""
    final_dir = os.path.join(out_dir, "final_model")
    os.makedirs(final_dir, exist_ok=True)
    tag = pipeline.run_tag(cfg, best_hp)
    n_epochs = best_hp["epochs"]

    test_idx = np.where(year_labels == test_year)[0]
    X_test, Y_test = pipeline.load_days(cfg, test_idx)

    # The scalers are fitted on the development years; the test year is only
    # transformed with them.
    X_dev_s, X_test_s = pipeline.prepare_split(cfg, X_dev, X_test, Y_dev, constant_fields)
    del X_test
    gc.collect()

    tf.keras.backend.clear_session()
    pipeline.set_seeds(args.train_seed)
    model = pipeline.build_model(cfg, best_hp, grid_shape)

    class Checkpoint(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            n = epoch + 1
            if n == n_epochs or (args.save_freq > 0 and n % args.save_freq == 0):
                path = os.path.join(final_dir, f"unet_{tag}_outer{test_year}.h5")
                self.model.NN.save(path)
                print(f"Saved model -> {path}", flush=True)

    history = model.fit(X_dev_s, Y_dev, epochs=n_epochs, batch_size=best_hp["batch_size"],
                        verbose=cfg.verbose, callbacks=[Checkpoint()])
    train_loss = history.history["loss"]
    assert len(train_loss) == n_epochs
    pipeline.save_loss_csv(
        os.path.join(final_dir, f"train_loss_UNet_{tag}_outer{test_year}.csv"), train_loss)

    plt.figure(figsize=(7, 5))
    plt.plot(np.arange(1, len(train_loss) + 1), train_loss, label="Training loss")
    plt.xlabel("Epoch")
    plt.ylabel("Mean CRPS loss")
    plt.title(f"Final model training loss (outer test {test_year})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(final_dir, f"train_loss_UNet_{tag}_outer{test_year}.png"),
                dpi=300, bbox_inches="tight")
    plt.close()

    # Outer test evaluation, with the last-epoch model only.
    params_test = pipeline.predict_params(model, X_test_s, best_hp["batch_size"])
    params_path = os.path.join(final_dir, f"params_UNet_{tag}_k{test_year}_test.npy")
    np.save(params_path, params_test)
    np.save(os.path.join(final_dir, f"test_dates_index_k{test_year}.npy"), test_idx)
    test_crps = pipeline.crps_pixelday(cfg, params_test, Y_test)
    print(f"OUTER TEST {test_year}: CRPS = {test_crps:.5f} | params -> {params_path}", flush=True)

    with open(summary_path, "w") as f:
        json.dump({
            "test_year": test_year,
            "dev_years": dev_years,
            "best_trial": best.number,
            "inner_cv_crps": best.value,
            "outer_test_crps": test_crps,
            "epochs": n_epochs,
            "hp": best_hp,
            "n_complete": len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))),
            "n_pruned": len(study.get_trials(deepcopy=False, states=(TrialState.PRUNED,))),
            "n_failed": len(study.get_trials(deepcopy=False, states=(TrialState.FAIL,))),
            "params_file": params_path,
        }, f, indent=2)


# ---------------------------------------------------------------------------- #
#                                   SUMMARY                                    #
# ---------------------------------------------------------------------------- #

def summarise(args, years):
    """One row per finished outer fold, with the hyperparameters it selected."""
    import csv

    rows = []
    for year in years:
        path = os.path.join(args.out_dir, f"outer_{year}", "final_summary.json")
        if not os.path.exists(path):
            print(f"outer {year}: not finished")
            continue
        with open(path) as f:
            summary = json.load(f)
        rows.append({"test_year": year,
                     "inner_cv_crps": summary["inner_cv_crps"],
                     "outer_test_crps": summary["outer_test_crps"],
                     "best_trial": summary["best_trial"],
                     **{f"hp_{k}": v for k, v in summary["hp"].items()}})
    if not rows:
        return

    keys = sorted({k for row in rows for k in row},
                  key=lambda k: (not k.startswith(("test", "inner", "outer", "best")), k))
    path = os.path.join(args.out_dir, "nested_cv_summary.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    crps = np.array([row["outer_test_crps"] for row in rows])
    print(f"Outer test CRPS over {len(rows)} folds: "
          f"mean = {crps.mean():.5f}, sd = {crps.std(ddof=0):.5f}")
    print(f"Saved -> {path}")


if __name__ == "__main__":
    args = build_parser().parse_args()
    print(args, flush=True)

    cfg = pipeline.config_from_args(args)
    years = pipeline.parse_years(args.years)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.summary:
        summarise(args, years)
    else:
        pipeline.report_devices()
        run_outer_fold(cfg, args, years, pipeline.resolve_outer_year(args, years))
