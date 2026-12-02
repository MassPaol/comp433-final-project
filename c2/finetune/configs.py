"""Every configuration the C2 fine-tuning sweep runs, written out explicitly.

Each value is the kwargs for `FinetuneMethod` (minus `seed`, which run.py sets per rep).
Stages run on the tuning seeds one after another. A stage is written only after the previous
stage's results are in, and the comment above it records why its candidates were chosen.
`FINAL` holds the selected `best` and `fast` configs (plus the naive full fine-tune anchor) that
run on the report seeds.
"""
import copy


def cfg(base, **changes):
    """Deep copy of `base` with top-level keys replaced (dict values merged one level deep)."""
    out = copy.deepcopy(base)
    for k, v in changes.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and v:
            out[k] = {**out[k], **v}
        else:
            out[k] = copy.deepcopy(v)
    return out


# ---- S0: anchors -------------------------------------------------------------
# Chosen before any results (no tuning yet). The backbone is the testbed's ViT-Ti/16
# (AugReg, ImageNet-21k -> ImageNet-1k).
#   s0_head:     the testbed's C2 example inside this method: frozen backbone, new linear head,
#                AdamW lr 1e-3, wd 0.01, constant LR, 10 epochs, batch 32 (here 4 balanced
#                batches of 25 per epoch instead of the testbed's 32/32/32/4). It must land near
#                Massimo's / Ammar's head-only numbers on the tuning seeds (~98.7-99.1%), which
#                checks the pipeline end to end.
#   s0_full:     naive full fine-tune: every weight trains at AdamW lr 1e-4, wd 0.05, warmup 10% +
#                cosine, 10 epochs (40 steps), no augmentation. A common default for ViT
#                fine-tuning (Steiner et al. 2021; Touvron et al. 2021), not tuned for 100 images.
#                The anchor for "what the tricks are worth".
#   s0_full_fc:  the same + flip + crop (pad 4 at 32 px), C1's basic augmentation.
HEAD = {
    "backbone": "vitti", "unfreeze": "head", "lp": "none",
    "lr_head": 1e-3, "lr_backbone": 0.0, "weight_decay": 0.01,
    "epochs": 10, "batch_size": 32, "warmup": 0.0, "schedule": "constant", "aug": {},
}
FULL = {
    "backbone": "vitti", "unfreeze": "full", "lp": "none",
    "lr_head": 1e-4, "lr_backbone": 1e-4, "llrd": 1.0, "weight_decay": 0.05,
    "epochs": 10, "batch_size": 32, "warmup": 0.1, "aug": {},
    "label_smoothing": 0.0, "drop_path": 0.0,
}

STAGES = {
    "s0": {
        "s0_head": HEAD,
        "s0_full": FULL,
        "s0_full_fc": cfg(FULL, aug={"flip": True, "crop": 4}),
    },
}


# ---- S1: unfreezing depth x backbone learning rate ----------------------------
# S0 result (T4, 2 reps): head 98.76 ± 0.86 (1.0 s); naive full fine-tune 98.34 (-0.41 pp vs head,
# 1/5 wins, most of it on dog-deer: 22 / 32 errors vs 16 / 22); full + flip + crop 98.21 (-0.13 vs
# full). Full fine-tuning fits the 100 images within 3 epochs and val acc is flat after that.
# Likely cause (Kumar et al. 2022): the random head's early gradients distort the features while the
# backbone trains at the same LR. -> S1 separates the LRs: head at the testbed's 1e-3, backbone
# 10-100x lower, and varies how many of the last blocks train (`s0_head` is the 0-block point).
# No augmentation: flip + crop did not help in S0 (it comes back in S3). 10 epochs, as in S0.
S1_DEPTHS = ["last1", "last2", "last4", "full"]
S1_LR_BACKBONE = [1e-5, 3e-5, 1e-4]
S1_BASE = cfg(FULL, lr_head=1e-3)

STAGES["s1"] = {
    f"s1_{d}_lr{lr:g}": cfg(S1_BASE, unfreeze=d, lr_backbone=lr)
    for d in S1_DEPTHS for lr in S1_LR_BACKBONE
}

# Independent training runs per (config, seed) on the tuning seeds.
STAGE_REPS = {"s0": 2, "s1": 2}
# Configs whose per-epoch curves (curves.py, tuning seeds only) are recorded.
CURVE_CONFIGS = ["s0_full", "s0_full_fc"]


# ---- Final configs (report seeds) -------------------------------------------
# Filled in after S4 by select.py with the team rule (common.sweep.select).
FINAL_SOURCE = {}
FINAL = {name: None for name in FINAL_SOURCE}


def get(config_id):
    """kwargs for `config_id`, looked up in FINAL and every stage."""
    if config_id in FINAL and FINAL[config_id] is not None:
        return copy.deepcopy(FINAL[config_id])
    for stage in STAGES.values():
        if config_id in stage:
            return copy.deepcopy(stage[config_id])
    raise KeyError(f"unknown config {config_id!r}")


def _resolve_final():
    for name, cid in FINAL_SOURCE.items():
        FINAL[name] = get(cid)


_resolve_final()
