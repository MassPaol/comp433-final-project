"""Summary tables of the final-split rows (results/final_eval.csv) for the report.

Accuracies are in %, and the +/- is the population std over instances (ddof=0), the
same convention as every other table in the report.
"""
import pandas as pd
from scipy.stats import wilcoxon

from common.sweep import hw_of
from final_eval.picks import PICKS

_NAME = {(p["challenge"], p["role"]): name for name, p in PICKS.items()}


def _on(df, hw):
    """Rows measured on `hw`, with a `pick` column (c1_best, ...)."""
    d = df[df["notes"].map(hw_of) == hw].copy()
    d["pick"] = [_NAME[(c, r)] for c, r in zip(d["challenge"], d["role"])]
    return d


def summarize(df, hw):
    """Per pick: instances run, accuracy mean/std (%), mean train and inference time.

    `infer_s` is the mean predict time over all test images of an instance;
    `infer_ms_per_img` divides it by the number of test images.
    """
    d = _on(df, hw)
    d["acc"] = d["test_acc"].astype(float) * 100
    d["ms_per_img"] = d["infer_time_s"].astype(float) / d["n_test"].astype(int) * 1000
    g = d.groupby("pick")
    s = pd.DataFrame({
        "n": g["instance"].nunique(),
        "acc_mean": g["acc"].mean(),
        "acc_std": g["acc"].std(ddof=0),
        "train_s": g["train_time_s"].mean(),
        "infer_s": g["infer_time_s"].mean(),
        "infer_ms_per_img": g["ms_per_img"].mean(),
    })
    return s.reindex([name for name in PICKS if name in s.index])


def per_instance(df, hw):
    """One row per instance: its class pair and each pick's test accuracy (%)."""
    d = _on(df, hw)
    acc = d.pivot_table(index="instance", columns="pick", values="test_acc") * 100
    acc = acc[[name for name in PICKS if name in acc.columns]]
    pairs = d.groupby("instance")["class_pair"].first()
    t = pd.concat([pairs, acc], axis=1)
    t.columns.name = None
    return t


def paired(df, hw, challenge):
    """best - fast of one challenge on the instances both ran: mean gap (pp), wins/losses/ties,
    and the Wilcoxon signed-rank p (scipy defaults, as in the rest of the report)."""
    t = per_instance(df, hw)
    d = (t[f"{challenge}_best"] - t[f"{challenge}_fast"]).dropna()
    nonzero = (d != 0).any()
    return {"n": len(d), "mean_pp": d.mean(), "wins": int((d > 0).sum()),
            "losses": int((d < 0).sum()), "ties": int((d == 0).sum()),
            "p": wilcoxon(d).pvalue if nonzero else float("nan")}


def main(argv=None):
    import argparse
    import os
    from final_eval.run import RESULTS_FILE
    p = argparse.ArgumentParser(description="Summary of the final-split results")
    p.add_argument("--hw", required=True)
    p.add_argument("--results", default=os.path.join("results", RESULTS_FILE))
    p.add_argument("--per-instance-out", default=None, help="also save the per-instance table here")
    a = p.parse_args(argv)
    df = pd.read_csv(a.results)
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(summarize(df, a.hw).round(3).to_string(), "\n")
        for challenge in ("c1", "c2"):
            r = paired(df, a.hw, challenge)
            print(f"{challenge} best - fast over {r['n']} instances: {r['mean_pp']:+.2f} pp, best wins "
                  f"{r['wins']}, loses {r['losses']}, ties {r['ties']}, Wilcoxon p = {r['p']:.4g}")
        t = per_instance(df, a.hw)
        print("\n" + t.round(2).to_string())
    if a.per_instance_out:
        t.round(2).to_csv(a.per_instance_out)
        print("per-instance table saved to", a.per_instance_out)


if __name__ == "__main__":
    main()
