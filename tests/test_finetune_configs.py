"""C2 fine-tuning configs and runner (tiny test ViT, CPU, no download)."""
import csv

import pytest

from c2.finetune import configs, run
from c2.finetune.method import FinetuneMethod


def test_ids_unique_across_stages():
    ids = [cid for stage in configs.STAGES.values() for cid in stage]
    assert len(ids) == len(set(ids))
    assert not set(ids) & set(configs.FINAL)


def test_no_config_repeated_across_stages():
    kws = [repr(sorted(kw.items())) for stage in configs.STAGES.values() for kw in stage.values()]
    assert len(kws) == len(set(kws))


def test_every_stage_config_builds():
    for stage in configs.STAGES.values():
        for kw in stage.values():
            FinetuneMethod(**kw)


def test_final_points_at_stage_configs():
    assert set(configs.FINAL) == set(configs.FINAL_SOURCE)
    for name, cid in configs.FINAL_SOURCE.items():
        assert configs.FINAL[name] == configs.get(cid)


def test_curve_configs_exist():
    for cid in configs.CURVE_CONFIGS:
        configs.get(cid)


def test_get_rejects_unknown():
    with pytest.raises(KeyError):
        configs.get("does_not_exist")


def test_s0_head_is_testbed_recipe():
    kw = configs.get("s0_head")
    assert kw["backbone"] == "vitti" and kw["unfreeze"] == "head"
    assert (kw["lr_head"], kw["weight_decay"], kw["epochs"], kw["batch_size"]) == (1e-3, 0.01, 10, 32)
    assert kw["schedule"] == "constant" and kw["aug"] == {}


def test_rep_of():
    assert run.rep_of("hw=colab-t4 rep=1 load_s=0.2") == 1
    assert run.rep_of("hw=colab-t4") == 0
    assert run.rep_of(float("nan")) == 0


def test_runner_writes_rows_and_diagnostics_and_resumes(tmp_path, monkeypatch):
    tiny = {"backbone": "test_vit.r160_in1k", "pretrained": False, "unfreeze": "last1",
            "epochs": 1, "batch_size": 50, "device": "cpu"}
    monkeypatch.setattr(configs, "get", lambda cid: dict(tiny))
    diag = tmp_path / "diag.csv"
    run.run_configs(["tiny"], [0, 1], "test-hw", reps=1, results_dir=str(tmp_path),
                    diag_file=str(diag))
    rows = list(csv.DictReader(open(tmp_path / "ryan.csv")))
    assert [r["seed"] for r in rows] == ["0", "1"]
    assert all(r["challenge"] == "c2" and r["method"] == "finetune" for r in rows)
    assert all("hw=test-hw rep=0" in r["notes"] and "steps=2" in r["notes"] for r in rows)
    d = list(csv.DictReader(open(diag)))
    assert [r["seed"] for r in d] == ["0", "1"]
    for r, row in zip(d, rows):
        assert abs(1 - int(r["errors"]) / 700 - float(row["val_acc"])) < 1e-9
        assert float(r["val_nll"]) > 0
    # Second call: everything is done, nothing new is written.
    run.run_configs(["tiny"], [0, 1], "test-hw", reps=1, results_dir=str(tmp_path),
                    diag_file=str(diag))
    assert len(list(csv.DictReader(open(tmp_path / "ryan.csv")))) == 2


def test_controls_are_head_only_and_left_out_of_selection():
    assert "s3_lp_only" in configs.CONTROLS and "s0_head" in configs.CONTROLS
    assert all(configs.get(cid)["unfreeze"] == "head" for cid in configs.CONTROLS)
    assert configs.FINAL_SOURCE["best"] not in configs.CONTROLS
    assert configs.FINAL_SOURCE["fast"] not in configs.CONTROLS
