"""The four configurations the team submits for the final evaluation.

Fixed before any method ran on the instructor's final splits. They were chosen on
the report seeds 10-19 (report section "Final Methods & Results", Table 13):

    c1 best  CNN from scratch, its `best` config        86.0 +/- 10.5 %
    c1 fast  hand-crafted + classical, its `fast` config 83.8 +/-  8.0 %
             (an exception to the 2 pp rule: as accurate as the CNN's fast recipe
              on the same pairs, and trains in 0.1 s instead of 3.7 s)
    c2 best  frozen ViT-S + logistic regression          98.7 +/-  2.7 %
    c2 fast  frozen ViT-Ti + logistic regression         97.3 +/-  4.0 %

Each pick names the method's own FINAL entry (`config_id`) and the tuning config it
resolved to when the picks were made (`source`), so a later edit to a method's
FINAL_SOURCE can't silently change what runs. `method_seed` is the CNN's training
seed: its report-seed rows are rep 0, i.e. CNNMethod(seed=0).
"""

PICKS = {
    "c1_best": {"challenge": "c1", "role": "best", "person": "ryan", "method": "cnn",
                "config_id": "best", "source": "s4_r_tta", "method_seed": 0},
    "c1_fast": {"challenge": "c1", "role": "fast", "person": "massimo", "method": "classical",
                "config_id": "fast", "source": "s4_hog+hsv_rbfsvm"},
    "c2_best": {"challenge": "c2", "role": "best", "person": "massimo", "method": "frozen_features",
                "config_id": "best", "source": "s4_vits_fp16"},
    "c2_fast": {"challenge": "c2", "role": "fast", "person": "massimo", "method": "frozen_features",
                "config_id": "fast", "source": "s4_vitti_fp16"},
}
