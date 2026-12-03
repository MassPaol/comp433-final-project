"""Diagnostic training curves on the TUNING seeds only.

    python -m c2.finetune.curves --config s0_full s0_full_fc --hw colab-t4

For each (config, tuning seed), trains once and records, after every epoch, the training loss,
the validation accuracy and the validation log-loss. Used to choose the epoch grid (a fixed epoch
count chosen on the tuning seeds is ordinary hyperparameter selection) and for a training-dynamics
figure. It is never used to stop a run early: `fit` itself never sees validation data, and report
seeds are refused.

Rows go to results/ryan_c2_curves.csv for --hw colab-t4, else results/local/ryan_c2_curves.csv:
    config_id, seed, class_pair, epoch, train_loss, val_acc, val_nll, hw
"""
import argparse
import csv
import os

from c2.finetune import configs
from c2.finetune.method import FinetuneMethod
from c2.finetune.run import DEFAULT_HW, PERSON, default_results_dir, nll, warm_up
from common import data

COLUMNS = ["config_id", "seed", "class_pair", "epoch", "train_loss", "val_acc", "val_nll", "hw"]


def curve(kw, seed, rep=0):
    """(class pair, [(epoch, train_loss, val_acc, val_nll)]) for one run on tuning seed `seed`."""
    if seed not in data.TUNE_SEEDS:
        raise ValueError(f"curves are for tuning seeds {data.TUNE_SEEDS} only, got {seed}")
    X, y, Xv, yv, classes = data.load_instance(seed)
    method = FinetuneMethod(seed=rep, **kw)
    xv = method.to_device(Xv)
    points = {}

    def on_epoch(epoch, model):
        p = method.probs(model, xv).cpu().numpy()
        points[epoch + 1] = (float((p.argmax(1) == yv).mean()), nll(p, yv))

    method.fit(X, y, callback=on_epoch)
    pair = f"{data.CLASS_NAMES[classes[0]]}-{data.CLASS_NAMES[classes[1]]}"
    return pair, [(e + 1, loss, *points[e + 1]) for e, loss in enumerate(method.history_)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", nargs="+", default=configs.CURVE_CONFIGS,
                   help="default: configs.CURVE_CONFIGS")
    p.add_argument("--seeds", nargs="+", type=int, default=data.TUNE_SEEDS)
    p.add_argument("--epochs", type=int, default=None,
                   help="override the config's epochs (e.g. train longer to see where it saturates)")
    p.add_argument("--hw", default=DEFAULT_HW)
    p.add_argument("--out", default=None,
                   help="default: <results dir for --hw>/ryan_c2_curves.csv")
    a = p.parse_args(argv)
    a.out = a.out or os.path.join(default_results_dir(a.hw), f"{PERSON}_c2_curves.csv")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    done = set()
    if not new:  # resumable: skip (config, seed, hw) curves already in the file
        with open(a.out, newline="") as f:
            done = {(r["config_id"], int(r["seed"]), r["hw"]) for r in csv.DictReader(f)}
    with open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(COLUMNS)
        for cid in a.config:
            kw = configs.get(cid)
            if a.epochs:
                kw["epochs"] = a.epochs
            label = cid if not a.epochs else f"{cid}@e{a.epochs}"
            warm_up(kw)
            for seed in a.seeds:
                if (label, seed, a.hw) in done:
                    print(f"{label} seed {seed}: already done, skipped", flush=True)
                    continue
                pair, rows = curve(kw, seed)
                for epoch, loss, acc, vnll in rows:
                    w.writerow([label, seed, pair, epoch, f"{loss:.5f}", f"{acc:.5f}",
                                f"{vnll:.5f}", a.hw])
                f.flush()
                accs = [r[2] for r in rows]
                print(f"{label} seed {seed} ({pair}): final val acc {accs[-1]:.4f}, "
                      f"best-epoch acc {max(accs):.4f}", flush=True)


if __name__ == "__main__":
    main()
