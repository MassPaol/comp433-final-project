"""Run the team's four submitted configs on the instructor's 50 final splits.

    python -m final_eval.run --hw colab-t4                         # all 4 picks x instances 1-50
    python -m final_eval.run --picks c2_best c2_fast --instances 1 2 --hw local-3070 --results-dir <dir>

The picks are fixed in final_eval/picks.py. Rows go to <results-dir>/final_eval.csv, one per
(pick, instance), with notes "hw=<tag> ..." (plus the method's own values, e.g. extract_s).
Only (pick, instance) pairs without a row for that hw tag are run, so an interrupted run
restarts with the same command. Summary tables: python -m final_eval.summary --hw colab-t4
"""
import csv
import importlib
import json
import os

import numpy as np

from common import data, harness, timing
from common.sweep import hw_of
from final_eval.picks import PICKS

SPLITS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits")
N_INSTANCES = 50
RESULTS_FILE = "final_eval.csv"
COLUMNS = ["challenge", "role", "person", "method", "config_id", "instance", "class_pair",
           "test_acc", "train_time_s", "infer_time_s", "n_test", "n_trainable_params", "notes"]

_test_cache = None


def load_cifar_test(root=None):
    """CIFAR-10 test set as (uint8 images (10000, 32, 32, 3), int labels (10000,))."""
    global _test_cache
    if _test_cache is None:
        from torchvision import datasets
        ds = datasets.CIFAR10(root=root or data.DATA_ROOT, train=False, download=True)
        _test_cache = (ds.data, np.asarray(ds.targets))
    return _test_cache


def load_arrays(instance, root=None):
    """One final-split instance (1..50) as arrays for Method.fit / Method.predict.

    Returns X_train uint8 (100, 32, 32, 3), y_train (100,), X_test uint8 (2000, 32, 32, 3),
    y_test (2000,) and the split's metadata. Labels are 0/1 by the split's label_mapping.
    Same images and labels as the instructor's load_final_splits.load_split, without
    going through PIL and transforms.
    """
    if isinstance(instance, bool) or not isinstance(instance, int) or not 1 <= instance <= N_INSTANCES:
        raise ValueError(f"instance must be an integer from 1 to {N_INSTANCES}, got {instance!r}")
    with open(os.path.join(SPLITS_DIR, f"split-{instance:02d}.json")) as f:
        meta = json.load(f)
    label_map = {int(k): v for k, v in meta["label_mapping"].items()}
    train_images, train_targets = data.load_cifar_train(root or data.DATA_ROOT)
    test_images, test_targets = load_cifar_test(root)
    tr, te = np.asarray(meta["train_indices"]), np.asarray(meta["test_indices"])
    y_train = np.array([label_map[int(t)] for t in train_targets[tr]], dtype=np.int64)
    y_test = np.array([label_map[int(t)] for t in test_targets[te]], dtype=np.int64)
    return train_images[tr], y_train, test_images[te], y_test, meta


def _configs(pick):
    return importlib.import_module(f"{pick['challenge']}.{pick['method']}.configs")


def check_picks(names=None):
    """Raise if a method's FINAL entry no longer resolves to the config pinned in picks.py."""
    for name in names or PICKS:
        pick = PICKS[name]
        now = _configs(pick).FINAL_SOURCE[pick["config_id"]]
        if now != pick["source"]:
            raise RuntimeError(
                f"{name}: {pick['challenge']}.{pick['method']} FINAL_SOURCE[{pick['config_id']!r}] is "
                f"now {now!r}, but the submitted config is {pick['source']!r} (final_eval/picks.py).")


def build_method(name):
    """A fresh, untrained Method for pick `name`, built from its pinned config."""
    pick = PICKS[name]
    kw = _configs(pick).get(pick["source"])
    if pick["method"] == "cnn":
        from c1.cnn.method import CNNMethod
        return CNNMethod(seed=pick["method_seed"], **kw)
    if pick["method"] == "classical":
        from c1.classical.method import ClassicalMethod
        return ClassicalMethod(**kw)
    if pick["method"] == "frozen_features":
        from c2.frozen_features.method import FrozenFeatureMethod
        return FrozenFeatureMethod(**kw)
    raise ValueError(f"{name}: no builder for method {pick['method']!r}")


def done_instances(path, name, hw):
    """Instances that already have a row for pick `name` on hardware `hw` in the CSV at `path`."""
    if not os.path.exists(path):
        return set()
    pick = PICKS[name]
    with open(path, newline="") as f:
        return {int(r["instance"]) for r in csv.DictReader(f)
                if r["challenge"] == pick["challenge"] and r["role"] == pick["role"]
                and hw_of(r["notes"]) == hw}


def _warm_up(build, name):
    """Untimed: one fit/predict on dummy images, so weight downloads and CUDA start-up never land
    inside a timed row."""
    rng = np.random.RandomState(0)
    X = rng.randint(0, 256, (20, 32, 32, 3)).astype(np.uint8)
    build(name).fit(X, np.array([0, 1] * 10)).predict(X)
    _release()


def _release():
    """Free the frozen-feature backbone cache and cached GPU memory between picks."""
    from c2.frozen_features import backbones as B
    B.clear_cache()


def _append(path, row):
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def run_picks(names, instances, hw, results_dir="results", load=load_arrays, build=build_method):
    """Run each pick on each instance that has no row yet for `hw`; return the new rows.

    Every instance gets a fresh, untrained method (C2: reloaded from the same pretrained
    checkpoint). `fit` is timed on the 100 training images and `predict` on all test images.
    Rows are appended to <results_dir>/final_eval.csv as they finish, so a crash or a
    Colab disconnect loses at most the instance in progress.
    """
    check_picks(names)
    path = os.path.join(results_dir, RESULTS_FILE)
    os.makedirs(results_dir, exist_ok=True)
    rows = []
    for name in names:
        pick = PICKS[name]
        todo = sorted(set(instances) - done_instances(path, name, hw))
        if not todo:
            print(f"{name}: all {len(instances)} instances already done on {hw}, skipped", flush=True)
            continue
        _warm_up(build, name)
        for instance in todo:
            X_train, y_train, X_test, y_test, meta = load(instance)
            model = build(name)
            with timing.Timer() as t_fit:
                model.fit(X_train, y_train)
            with timing.Timer() as t_pred:
                pred = np.asarray(model.predict(X_test))
            if pred.shape != y_test.shape:
                raise ValueError(f"{name}: predict returned shape {pred.shape}, expected {y_test.shape}")
            row = {"challenge": pick["challenge"], "role": pick["role"], "person": pick["person"],
                   "method": pick["method"], "config_id": pick["config_id"], "instance": instance,
                   "class_pair": "-".join(meta["class_names"]),
                   "test_acc": float((pred == y_test).mean()),
                   "train_time_s": t_fit.seconds, "infer_time_s": t_pred.seconds,
                   "n_test": len(y_test), "n_trainable_params": model.n_trainable_params(),
                   "notes": harness._row_notes(f"hw={hw}", model)}
            _append(path, row)
            rows.append(row)
            print(f"{name} instance {instance:2d} ({row['class_pair']}): acc {row['test_acc']:.4f} "
                  f"| fit {row['train_time_s']:.2f}s | predict {row['infer_time_s']:.2f}s", flush=True)
        _release()
    return rows


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--picks", nargs="+", choices=list(PICKS), default=list(PICKS))
    p.add_argument("--instances", nargs="+", type=int, default=list(range(1, N_INSTANCES + 1)))
    p.add_argument("--hw", required=True, help="hardware tag, e.g. colab-t4")
    p.add_argument("--results-dir", default="results")
    a = p.parse_args(argv)
    run_picks(a.picks, a.instances, a.hw, a.results_dir)


if __name__ == "__main__":
    main()
