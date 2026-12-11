import csv
import os
import time
from collections import Counter

import numpy as np
import pytest

from common import data
from final_eval import run

HAVE_CIFAR = os.path.isdir(os.path.join(data.DATA_ROOT, "cifar-10-batches-py"))
needs_cifar = pytest.mark.skipif(not HAVE_CIFAR, reason="CIFAR-10 not found under COMP433_DATA")


# ---- loading the instructor's splits as uint8 arrays ------------------------------------------

@needs_cifar
def test_load_arrays_shapes_and_class_balance():
    X, y, Xt, yt, meta = run.load_arrays(1)
    assert X.shape == (100, 32, 32, 3) and X.dtype == np.uint8
    assert Xt.shape == (2000, 32, 32, 3) and Xt.dtype == np.uint8
    assert Counter(y.tolist()) == {0: 50, 1: 50}
    assert Counter(yt.tolist()) == {0: 1000, 1: 1000}
    assert meta["class_names"] == ["dog", "ship"]  # split-01.json: classes 5, 8 -> labels 0, 1


@needs_cifar
def test_load_arrays_matches_the_instructors_loader():
    """Same images, same order, same 0/1 labels as the instructor's load_split (via PIL)."""
    from final_eval.load_final_splits import load_split
    X, y, Xt, yt, _ = run.load_arrays(2)
    train_set, test_set, _ = load_split(2, None, None, data_root=data.DATA_ROOT, download=False)
    for ours_X, ours_y, theirs in [(X, y, train_set), (Xt, yt, test_set)]:
        assert len(theirs) == len(ours_X)
        for i in range(len(theirs)):
            image, label = theirs[i]
            assert np.array_equal(np.asarray(image), ours_X[i]) and label == ours_y[i]


@pytest.mark.parametrize("bad", [0, 51, True, "1"])
def test_load_arrays_rejects_unknown_instances(bad):
    with pytest.raises(ValueError):
        run.load_arrays(bad)


# ---- the four picks --------------------------------------------------------------------------

def test_build_method_makes_each_pinned_config():
    from c1.classical import configs as classical_cfg
    from c1.classical.method import ClassicalMethod
    from c1.cnn import configs as cnn_cfg
    from c1.cnn.method import CNNMethod
    from c2.frozen_features import configs as frozen_cfg
    from c2.frozen_features.method import FrozenFeatureMethod
    want = {
        "c1_best": CNNMethod(seed=0, **cnn_cfg.STAGES["s4"]["s4_r_tta"]),
        "c1_fast": ClassicalMethod(**classical_cfg.STAGES["s4"]["s4_hog+hsv_rbfsvm"]),
        "c2_best": FrozenFeatureMethod(**frozen_cfg.STAGES["s4"]["s4_vits_fp16"]),
        "c2_fast": FrozenFeatureMethod(**frozen_cfg.STAGES["s4"]["s4_vitti_fp16"]),
    }
    for name, expected in want.items():
        got = run.build_method(name)
        assert type(got) is type(expected), name
        assert got.hparams == expected.hparams, name
    assert run.build_method("c1_best") is not run.build_method("c1_best")


def test_check_picks_passes_on_the_current_configs():
    run.check_picks()


def test_check_picks_refuses_a_changed_final_source(monkeypatch):
    from c1.cnn import configs as cnn_cfg
    monkeypatch.setitem(cnn_cfg.FINAL_SOURCE, "best", "s4_f_e200")
    with pytest.raises(RuntimeError, match="c1_best"):
        run.check_picks()


# ---- the run loop (fake method and loader, so expected values are hand-derived) ----------------

class ThresholdMethod:
    """Fake Method: label 1 when an image's mean pixel is above 127. Refuses a second fit."""

    def __init__(self):
        self.fitted = False

    def fit(self, X, y):
        assert not self.fitted, "fit called twice on the same model"
        time.sleep(0.02)
        self.fitted = True
        return self

    def predict(self, X):
        time.sleep(0.01)
        return (X.reshape(len(X), -1).mean(1) > 127).astype(np.int64)

    def n_trainable_params(self):
        return 7

    def extra_notes(self):
        return {"extract_s": 0.5}


def fake_load(instance):
    """2 dark + 2 bright training images; test labels [0, 1, 1, 1] on dark, dark, bright, bright
    images, so ThresholdMethod gets 3 of 4 right."""
    dark, bright = np.zeros((2, 32, 32, 3), np.uint8), np.full((2, 32, 32, 3), 255, np.uint8)
    X = np.concatenate([dark, bright])
    names = {1: ["cat", "dog"], 2: ["ship", "truck"], 3: ["bird", "frog"]}[instance]
    return X, np.array([0, 0, 1, 1]), X.copy(), np.array([0, 1, 1, 1]), {"class_names": names}


def _run(tmp_path, instances, hw="test-hw", picks=("c1_fast",)):
    return run.run_picks(list(picks), instances, hw, results_dir=str(tmp_path),
                         load=fake_load, build=lambda name: ThresholdMethod())


def _csv_rows(tmp_path):
    with open(tmp_path / "final_eval.csv", newline="") as f:
        return list(csv.DictReader(f))


def test_run_writes_one_row_per_instance(tmp_path):
    rows = _run(tmp_path, [1, 2])
    assert [r["instance"] for r in rows] == [1, 2]
    r = rows[0]
    assert (r["challenge"], r["role"], r["person"], r["method"], r["config_id"]) == \
        ("c1", "fast", "massimo", "classical", "fast")
    assert r["class_pair"] == "cat-dog" and rows[1]["class_pair"] == "ship-truck"
    assert r["test_acc"] == 0.75 and r["n_test"] == 4 and r["n_trainable_params"] == 7
    assert r["notes"] == "hw=test-hw extract_s=0.5"
    assert r["train_time_s"] >= 0.02 and r["infer_time_s"] >= 0.01
    on_disk = _csv_rows(tmp_path)
    assert [(d["instance"], d["test_acc"]) for d in on_disk] == [("1", "0.75"), ("2", "0.75")]


def test_run_resumes_and_keeps_hardware_apart(tmp_path):
    _run(tmp_path, [1, 2])
    assert [r["instance"] for r in _run(tmp_path, [1, 2, 3])] == [3]
    assert _run(tmp_path, [1, 2, 3]) == []
    assert [r["instance"] for r in _run(tmp_path, [1], hw="other-hw")] == [1]
    assert len(_csv_rows(tmp_path)) == 4


def test_run_logs_each_pick_separately(tmp_path):
    rows = _run(tmp_path, [1], picks=("c2_best", "c2_fast"))
    assert [(r["challenge"], r["role"]) for r in rows] == [("c2", "best"), ("c2", "fast")]


def test_run_stops_before_running_if_a_pick_drifted(tmp_path, monkeypatch):
    from c1.classical import configs as classical_cfg
    monkeypatch.setitem(classical_cfg.FINAL_SOURCE, "fast", "s4_hog+hsv_lrcv")
    with pytest.raises(RuntimeError):
        _run(tmp_path, [1])
    assert not (tmp_path / "final_eval.csv").exists()


# ---- summary tables for the report -----------------------------------------------------------

def _rows(challenge, role, accs, hw="colab-t4", train=None, infer=0.2, n_test=2000):
    train = train or [1.0] * len(accs)
    return [{"challenge": challenge, "role": role, "instance": i + 1, "class_pair": f"pair{i + 1}",
             "test_acc": a, "train_time_s": t, "infer_time_s": infer, "n_test": n_test,
             "notes": f"hw={hw}"} for i, (a, t) in enumerate(zip(accs, train))]


def test_summarize_reports_population_std_and_per_image_time():
    import pandas as pd
    from final_eval import summary
    df = pd.DataFrame(_rows("c1", "best", [0.9, 0.8, 1.0], train=[10.0, 20.0, 30.0])
                      + _rows("c1", "best", [0.0], hw="local-3070"))
    s = summary.summarize(df, "colab-t4")
    row = s.loc["c1_best"]
    assert row["n"] == 3
    assert row["acc_mean"] == pytest.approx(90.0)
    assert row["acc_std"] == pytest.approx(8.16497, abs=1e-4)  # sqrt((0 + 10^2 + 10^2) / 3)
    assert row["train_s"] == pytest.approx(20.0)
    assert row["infer_s"] == pytest.approx(0.2)
    assert row["infer_ms_per_img"] == pytest.approx(0.1)  # 0.2 s / 2000 images
    assert list(s.index) == ["c1_best"]


def test_per_instance_puts_each_accuracy_in_its_pick_column():
    import pandas as pd
    from final_eval import summary
    df = pd.DataFrame(_rows("c2", "best", [0.99, 0.95]) + _rows("c2", "fast", [0.97, 0.90]))
    t = summary.per_instance(df, "colab-t4")
    assert list(t.columns) == ["class_pair", "c2_best", "c2_fast"]
    assert t.loc[2, "class_pair"] == "pair2"
    assert t.loc[2, "c2_best"] == pytest.approx(95.0) and t.loc[2, "c2_fast"] == pytest.approx(90.0)


def test_paired_compares_best_and_fast_on_the_same_instances():
    import pandas as pd
    from final_eval import summary
    best = [0.90, 0.80, 1.00, 0.70, 0.60]
    fast = [0.89, 0.78, 0.97, 0.66, 0.55]  # best ahead by 1, 2, 3, 4, 5 pp
    df = pd.DataFrame(_rows("c1", "best", best) + _rows("c1", "fast", fast))
    p = summary.paired(df, "colab-t4", "c1")
    assert p["n"] == 5 and p["wins"] == 5 and p["losses"] == 0 and p["ties"] == 0
    assert p["mean_pp"] == pytest.approx(3.0)
    assert p["p"] == pytest.approx(0.0625)  # exact two-sided Wilcoxon, all 5 positive: 2 / 2^5
