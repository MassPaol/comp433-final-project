# Final evaluation

**Owner:** Massimo

Runs the team's four submitted configurations on the instructor's 50 final splits,
through each method's own `fit` / `predict`.

| Pick | Challenge | Method | Config (pinned tuning config) |
|---|---|---|---|
| `c1_best` | C1 | CNN from scratch (`c1/cnn`) | `best` (`s4_r_tta`), training seed 0 |
| `c1_fast` | C1 | Hand-crafted + classical (`c1/classical`) | `fast` (`s4_hog+hsv_rbfsvm`) |
| `c2_best` | C2 | Frozen features (`c2/frozen_features`) | `best` (`s4_vits_fp16`) |
| `c2_fast` | C2 | Frozen features (`c2/frozen_features`) | `fast` (`s4_vitti_fp16`) |

The picks live in [`picks.py`](picks.py) and were committed before any method ran on
the final splits. The runner refuses to start if a method's `FINAL_SOURCE` no longer
matches the pinned config.

## Files

| File | What it is |
|---|---|
| `splits/split-01.json` … `split-50.json`, `manifest.json`, `README.txt`, `load_final_splits.py` | The instructor's release (COMP433-Final-Project-Splits-2026, version 2026-12-04), unchanged. `final_splits.npz` holds the same indices and is not committed (`*.npz` is git-ignored). |
| `picks.py` | The four submitted configurations. |
| `run.py` | Loads each split as uint8 arrays, runs every pick on every instance, logs one row per (pick, instance). |
| `summary.py` | Mean ± std over instances (population std, as in the rest of the report), times, per-instance table, paired best − fast with a Wilcoxon test. |

## Protocol

- Each instance: 100 training images (50 per class) from the CIFAR-10 training set, and all
  2,000 test images of its two classes from the CIFAR-10 **test** set. Labels 0/1 follow the
  split's `label_mapping`. `run.load_arrays` gives the same images and labels as the instructor's
  `load_split` (checked in `tests/test_final_eval.py`).
- Every instance gets a fresh, untrained method; C2 methods reload the same pretrained
  checkpoint each time. No setting changes between instances.
- Train time is the wall-clock of `fit` on the 100 images (feature extraction included).
  Inference time is `predict` on all 2,000 test images; `summary.py` also gives it per image.
  An untimed warm-up (one fit / predict on dummy images) runs before each pick, so weight
  downloads and CUDA start-up never land in a timed row.
- All 50 instances, in order, for all four picks. Reported times come from a Colab T4.

## Run

On a Colab T4: open [`notebooks/massimo/final_eval.ipynb`](../notebooks/massimo/final_eval.ipynb)
and run all cells. It logs to Google Drive, so a disconnect loses nothing, then commits
`results/final_eval.csv` and `results/final_eval_per_instance.csv` and pushes them.

From a shell (CIFAR-10 under `COMP433_DATA`, downloaded on first use):

```bash
python -m final_eval.run --hw colab-t4                     # 4 picks x instances 1-50 -> results/final_eval.csv
python -m final_eval.summary --hw colab-t4 --per-instance-out results/final_eval_per_instance.csv
```

`--picks` and `--instances` run a subset. Re-running the same command skips every
(pick, instance) that already has a row for that `--hw` tag.
