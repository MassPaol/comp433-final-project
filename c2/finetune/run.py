"""Run C2 fine-tuning configs through the shared harness.

    python -m c2.finetune.run --stage s0 --seeds tune --hw colab-t4
    python -m c2.finetune.run --config best fast --seeds report --hw colab-t4

Rows go to results/ryan.csv (challenge c2, method finetune) with notes "hw=<tag> rep=<k> ..."
when --hw is colab-t4 (the rows the report uses), and to results/local/ryan.csv for any other
hardware tag (a first look only, never committed). A rep is an independent training run (method
seed k) on the same problem instance. Only (config, seed, hw, rep) combinations without a row yet
are run, so an interrupted sweep restarts with the same command.

Before each config's timed runs, an untimed warm-up downloads the checkpoint (if needed) and
runs one tiny fit, so CUDA/cuDNN start-up and network time never land inside a timed `fit`.

Ceiling diagnostics: the tuning seeds are ~99% accurate already, so after each run the
validation log-loss and error count are appended to results/local/ryan_c2_diag.csv. They are
computed from the probabilities `predict` already returned and the validation labels the
harness already scores. They guide which candidates go into the next stage only. The final
best/fast selection uses accuracy and the team rule, like every other method.
"""
import argparse
import csv
import os
import re

import numpy as np

from c2.finetune import configs
from c2.finetune.method import FinetuneMethod
from common import data, harness
from common.sweep import hw_of, merge_results  # noqa: F401  (merge_results: for the notebook)

PERSON = "ryan"
CHALLENGE = "c2"
METHOD = "finetune"
DEFAULT_HW = "local-cpu"
REPORT_HW = "colab-t4"
RESULTS_DIR = "results"              # report rows (hw=colab-t4), committed
LOCAL_RESULTS_DIR = "results/local"  # every other hw tag, and the diagnostics; never committed
DIAG_FILE = os.path.join(LOCAL_RESULTS_DIR, f"{PERSON}_c2_diag.csv")
DIAG_COLUMNS = ["config_id", "seed", "rep", "hw", "val_acc", "errors", "val_nll", "train_loss"]
SEED_SETS = {"tune": data.TUNE_SEEDS, "report": data.REPORT_SEEDS}


def default_results_dir(hw):
    """Where rows for hardware tag `hw` go when --results-dir isn't given."""
    return RESULTS_DIR if hw == REPORT_HW else LOCAL_RESULTS_DIR


def rep_of(notes):
    """The rep number in a notes string ("hw=colab-t4 rep=1" -> 1); rows without one are rep 0."""
    if not isinstance(notes, str):
        return 0
    m = re.search(r"rep=(\d+)", notes)
    return int(m.group(1)) if m else 0


def own_rows(df):
    """Only this method's rows: results/ryan.csv also holds Ryan's C1 CNN."""
    return df[(df["challenge"] == CHALLENGE) & (df["method"] == METHOD)]


def missing_seeds(path, config_id, seeds, hw, rep):
    """Seeds with no row yet for (config_id, hw, rep) in the results CSV at `path`."""
    if not os.path.exists(path):
        return list(seeds)
    with open(path, newline="") as f:
        done = {int(r["seed"]) for r in csv.DictReader(f)
                if r["challenge"] == CHALLENGE and r["method"] == METHOD
                and r["config_id"] == config_id and hw_of(r["notes"]) == hw
                and rep_of(r["notes"]) == rep}
    return [s for s in seeds if s not in done]


def warm_up(kw):
    """Untimed: download the checkpoint and run one tiny fit + predict with this config."""
    rng = np.random.default_rng(0)
    X = rng.integers(0, 256, size=(8, 32, 32, 3)).astype(np.uint8)
    y = np.array([0, 1] * 4)
    m = FinetuneMethod(**{**kw, "epochs": 1, "batch_size": 8})
    m.fit(X, y).predict(X)


def nll(probs, y):
    """Mean negative log-likelihood of the true labels (probabilities clipped at 1e-7)."""
    p = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0)
    return float(-np.log(p).mean())


def write_diagnostics(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=DIAG_COLUMNS)
        if new:
            w.writeheader()
        w.writerows(rows)


def run_configs(config_ids, seeds, hw, reps=1, results_dir="results", overrides=None,
                diag_file=DIAG_FILE):
    """Run every (config, rep) on `seeds`. `overrides` (e.g. {"epochs": 1}) is for smoke tests only."""
    path = os.path.join(results_dir, f"{PERSON}.csv")
    for i, cid in enumerate(config_ids, 1):
        kw = {**configs.get(cid), **(overrides or {})}
        warmed = False
        for rep in range(reps):
            todo = missing_seeds(path, cid, seeds, hw, rep)
            tag = f"[{i}/{len(config_ids)}] {cid} rep {rep}"
            if not todo:
                print(f"{tag}: already done, skipped", flush=True)
                continue
            if not warmed:
                warm_up(kw)
                warmed = True
            # Keep only the latest model alive: when the harness asks for the next one, keep the
            # finished one's validation probabilities and final train loss, and drop its weights.
            done, live = [], []

            def finish(m):
                done.append((m.last_probs_, m.history_[-1] if m.history_ else None))

            def factory(kw=kw, rep=rep):
                if live:
                    finish(live.pop())
                m = FinetuneMethod(seed=rep, **kw)
                live.append(m)
                return m

            rows = harness.run(factory, todo, challenge=CHALLENGE, person=PERSON,
                               method_name=METHOD, config_id=cid, notes=f"hw={hw} rep={rep}",
                               results_dir=results_dir)
            finish(live.pop())
            diag = []
            for row, (probs, loss) in zip(rows, done):
                yv = data.load_instance(row["seed"])[3]
                diag.append({"config_id": cid, "seed": row["seed"], "rep": rep, "hw": hw,
                             "val_acc": f"{row['val_acc']:.5f}",
                             "errors": int((probs.argmax(1) != yv).sum()),
                             "val_nll": f"{nll(probs, yv):.5f}",
                             "train_loss": "" if loss is None else f"{loss:.5f}"})
            write_diagnostics(diag_file, diag)
            acc = np.array([r["val_acc"] for r in rows])
            fit = np.mean([r["train_time_s"] for r in rows])
            errs = sum(d["errors"] for d in diag)
            print(f"{tag}: acc {acc.mean():.4f} +/- {acc.std():.4f} | errors {errs} | "
                  f"nll {np.mean([float(d['val_nll']) for d in diag]):.4f} | fit {fit:.1f}s | "
                  f"seeds {todo}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--stage", choices=sorted(configs.STAGES))
    which.add_argument("--config", nargs="+")
    p.add_argument("--seeds", choices=sorted(SEED_SETS), required=True)
    p.add_argument("--reps", type=int, default=None,
                   help="default: configs.STAGE_REPS for --stage, 1 for --config")
    p.add_argument("--hw", default=DEFAULT_HW)
    p.add_argument("--results-dir", default=None,
                   help=f"default: {RESULTS_DIR} for --hw {REPORT_HW}, else {LOCAL_RESULTS_DIR}")
    p.add_argument("--diag-file", default=DIAG_FILE,
                   help=f"where the val log-loss / error diagnostics go (default: {DIAG_FILE})")
    p.add_argument("--smoke-epochs", type=int, default=None,
                   help="override epochs (smoke tests only; use a separate --hw and --results-dir)")
    a = p.parse_args(argv)
    ids = list(configs.STAGES[a.stage]) if a.stage else a.config
    reps = a.reps or (configs.STAGE_REPS.get(a.stage, 1) if a.stage else 1)
    overrides = {"epochs": a.smoke_epochs} if a.smoke_epochs else None
    results_dir = a.results_dir or default_results_dir(a.hw)
    run_configs(ids, SEED_SETS[a.seeds], a.hw, reps, results_dir, overrides, a.diag_file)


if __name__ == "__main__":
    main()
