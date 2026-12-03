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

# ---- S2: LP-FT and LR structure ----------------------------------------------
# S1 result (T4, 2 reps, vs s0_head 98.76): last4 lr1e-4 98.97 (+0.21, 4/5, fewest errors, lowest
# NLL); last2 lr1e-4 98.89; full lr3e-5 / 1e-5 98.83; full lr1e-4 98.46. Partial fine-tuning at a low
# backbone LR is WORSE than the head alone (last1 lr1e-5: -0.71, 0/5) and has a higher train loss
# than s0_head: S1's warmup + cosine and wd 0.05 leave the head undertrained, compared with s0_head's
# constant 1e-3. -> S2 measures that confound (head only under the S1 schedule), removes it with
# LP-FT (the head starts trained, then head and backbone fine-tune at the same LR, as in Kumar et
# al. 2022), tries layer-wise LR decay on the full model, and checks length, batch size and a
# stronger head LR on the best S1 config.
S2_LAST4 = cfg(S1_BASE, unfreeze="last4", lr_backbone=1e-4)
S2_FULL = cfg(S1_BASE, unfreeze="full", lr_backbone=3e-5)

STAGES["s2"] = {
    "s2_head_cos": cfg(S1_BASE, unfreeze="head"),
    **{f"s2_{name}_lp{lp}": cfg(base, lp=lp, lr_head=base["lr_backbone"])
       for name, base in [("last4", S2_LAST4), ("full", S2_FULL)] for lp in ["lr", "sgd"]},
    **{f"s2_full_llrd{d:g}": cfg(S1_BASE, unfreeze="full", lr_backbone=1e-4, llrd=d)
       for d in [0.65, 0.75, 0.9]},
    "s2_last4_e5": cfg(S2_LAST4, epochs=5),
    "s2_last4_e20": cfg(S2_LAST4, epochs=20),
    "s2_last4_bs16": cfg(S2_LAST4, batch_size=16),
    "s2_last4_bs100": cfg(S2_LAST4, batch_size=100),
    "s2_last4_head3e-3": cfg(S2_LAST4, lr_head=3e-3),
}

# ---- S3: LP-FT knobs, and augmentation / regularization one at a time ----------
# S2 result (T4, 2 reps, vs s0_head 98.76): LP by logistic regression then fine-tuning works:
# full 99.44 (+0.69, 5/5), last4 99.39 (+0.63, 5/5), +1.0-1.1 pp on dog-deer, errors 39-43 vs 87.
# LP by 10 AdamW epochs does not (+0.19 last4, -0.24 full). The S1 confound is confirmed (head only
# under the S1 schedule: -0.81). LLRD 0.75 ~ last4. Full batch -2.53, 5 epochs -0.26.
# Selection now: best = s2_last4_lplr (99.39, 1.32 s), fast = s2_last4_e5 (98.50, 0.89 s).
# -> S3 on base s2_last4_lplr: LP alone (0 epochs; how much the fine-tuning itself adds), LP
#    strength, length, LR; then each augmentation / regularization alone.
S3_BASE = STAGES["s2"]["s2_last4_lplr"]

STAGES["s3"] = {
    "s3_lp_only": cfg(S3_BASE, unfreeze="head", epochs=0),
    "s3_lpC0.1": cfg(S3_BASE, lp_C=0.1),
    "s3_lpC1": cfg(S3_BASE, lp_C=1.0),
    "s3_e20": cfg(S3_BASE, epochs=20),
    "s3_lr3e-5": cfg(S3_BASE, lr_head=3e-5, lr_backbone=3e-5),
    "s3_flip": cfg(S3_BASE, aug={"flip": True}),
    "s3_flipcrop": cfg(S3_BASE, aug={"flip": True, "crop": 4}),
    "s3_ra": cfg(S3_BASE, aug={"randaugment": {"n": 2, "m": 9}}),
    "s3_mixup": cfg(S3_BASE, aug={"mixup": 1.0}),
    "s3_ls": cfg(S3_BASE, label_smoothing=0.1),
    "s3_dp": cfg(S3_BASE, drop_path=0.1),
}

# ---- S4: scale and cost ------------------------------------------------------
# S3 result (T4, 2 reps, vs s2_last4_lplr 99.39): nothing on top of LP-FT clears noise. LP strength,
# 20 epochs, LR 3e-5, flip, flip + crop, RandAugment, mixup, label smoothing, drop-path all land at
# 99.21-99.37 (all within 0.2 pp). Label smoothing and mixup raise val NLL 4-5x. The control matters
# most: LP alone (logistic regression on frozen features, no fine-tuning) is 99.23 in 0.54 s, the same
# as Massimo's frozen `fast`. Fine-tuning after it adds +0.16 pp (4/5, Wilcoxon p = 0.38) and cuts val
# NLL 0.160 -> 0.024, and on dog-deer LP alone is slightly better (98.57 vs 98.29). The curves peak at
# epoch 3-5 (last4 99.46 at e5, full 99.60 at e3-4) and drift down after.
# Head-only configs (`unfreeze="head"`) are controls, not fine-tuning candidates: select.py ranks them
# but leaves them out of best / fast (see CONTROLS below).
# -> S4: 5 epochs; the frozen first blocks cached (cache_prefix; exact same model, it only skips
#    recomputing frozen activations); depth again at 5 epochs for the fast pick; flip TTA; the
#    recipe on ViT-S and ViT-B, each with its own LP-only control.
S4_BASE = cfg(S3_BASE, epochs=5, cache_prefix=True)

STAGES["s4"] = {
    "s4_last4_e10": cfg(S3_BASE, cache_prefix=True),  # = s2_last4_lplr, cached: the time saving
    "s4_last4": S4_BASE,
    "s4_last2": cfg(S4_BASE, unfreeze="last2"),
    "s4_last1": cfg(S4_BASE, unfreeze="last1"),
    "s4_last4_tta": cfg(S4_BASE, tta_flip=True),
    "s4_full": cfg(S3_BASE, unfreeze="full", epochs=5),
    **{f"s4_{b}_last4": cfg(S4_BASE, backbone=b) for b in ["vits", "vitb"]},
    **{f"s4_{b}_lp_only": cfg(STAGES["s3"]["s3_lp_only"], backbone=b) for b in ["vits", "vitb"]},
}

# ---- S5: whole image, and the last checks before the report run ---------------
# S4 result (T4, 2 reps, vs s2_last4_lplr 99.39 / 1.32 s): the cached prefix gives the identical
# model (99.39, same per-seed numbers) in 1.04 s. 5 epochs hurt last 4 (99.29, dog-deer -0.50) and
# full (99.00, 0/5): the curves' epoch-5 peak was under a 10-epoch cosine, and a 5-epoch cosine is a
# different schedule. last 1 at 5 epochs holds (99.39, 0.58 s, dog-deer 98.64); last 2 99.36. Flip
# TTA +0.02 (nothing). Scale: ViT-S LP-FT 99.54 vs its LP only 99.46 (+0.08); ViT-B LP-FT 99.59 vs
# LP only 99.69 (-0.10). On dog-deer LP only beats LP-FT at every size. Our LP-only numbers equal
# Massimo's LR C=0.01 at each size (99.23 / 99.46 / 99.69), but his frozen best (ViT-S, 99.77)
# feeds the whole image (crop_pct 1.0: no center crop of the upsampled 32 px image), and that is
# where his last +0.3 pp came from.
# Rule over fine-tuning configs: best = fast = s4_last1 (everything is within 0.5 pp of the top).
# -> S5: the whole image on the three LP-FT candidates (one per size), last 1 at 10 epochs, and a
#    cheap ViT-S variant (last 1).
STAGES["s5"] = {
    "s5_last1_crop1": cfg(STAGES["s4"]["s4_last1"], crop_pct=1.0),
    "s5_vits_last4_crop1": cfg(STAGES["s4"]["s4_vits_last4"], crop_pct=1.0),
    "s5_vitb_last4_crop1": cfg(STAGES["s4"]["s4_vitb_last4"], crop_pct=1.0),
    "s5_last1_e10": cfg(STAGES["s4"]["s4_last1"], epochs=10),
    "s5_vits_last1": cfg(STAGES["s4"]["s4_last1"], backbone="vits"),
}

# ---- S6: the one missing control -------------------------------------------
# S5 result (T4, 2 reps): the whole image helps ViT-S only (LP -> last 4: 99.54 -> 99.70, +0.16, 3/0,
# dog-deer +0.57; now the top config), not ViT-Ti last 1 (-0.10) or ViT-B last 4 (-0.06): the same
# pattern as Massimo's frozen features (+0.26 / -0.06 / -0.06). last 1 at 10 epochs = 5 epochs
# (-0.01); ViT-S last 1 = ViT-S last 4 (99.54, 1.39 s). Rule over fine-tuning configs: top =
# s5_vits_last4_crop1 (99.70); best = fast = s4_last1 (99.39, 0.58 s, the fastest within 0.5 pp).
# -> the report run measures LP-FT against LP only at each size with the same preprocessing, so ViT-S
#    needs an LP-only control on the whole image. Not a candidate (head only): run on the tuning seeds
#    too so it sits next to Massimo's frozen ViT-S best (99.77, also the whole image).
STAGES["s6"] = {
    "s6_vits_lp_only_crop1": cfg(STAGES["s4"]["s4_vits_lp_only"], crop_pct=1.0),
}

# Independent training runs per (config, seed) on the tuning seeds.
STAGE_REPS = {"s0": 2, "s1": 2, "s2": 2, "s3": 2, "s4": 2, "s5": 2, "s6": 2}
# Configs whose per-epoch curves (curves.py, tuning seeds only) are recorded.
CURVE_CONFIGS = ["s0_full", "s0_full_fc", "s2_last4_lplr", "s2_full_lplr"]
# Configs that train no backbone weight (head only): reference points for "what fine-tuning adds",
# ranked by select.py but never picked as best / fast.
CONTROLS = sorted(cid for stage in STAGES.values() for cid, kw in stage.items()
                  if kw["unfreeze"] == "head")


# ---- Final configs (report seeds) -------------------------------------------
# best / fast: `python -m c2.finetune.select --hw colab-t4` over every fine-tuning config of S0-S5
# (T4, 2 reps; head-only controls excluded) with the team rule (common.sweep.select):
#   top:  s5_vits_last4_crop1  99.70 +/- 0.35  1.63 s
#   best: s4_last1             99.39 +/- 0.40  0.58 s  (fastest within 0.5 pp of top)
#   fast: s4_last1             (nothing faster is within 2 pp of best: best = fast)
# Both names run, so this method has `best` and `fast` rows like every other method.
# naive_full: the S0 naive full fine-tune, the "what the recipe is worth" anchor (fixed at S0).
# Per backbone size, the best LP-FT config on the tuning seeds and its LP-only control with the same
# preprocessing, so "what fine-tuning adds" and "fine-tuned vs Massimo's frozen" are measured on the
# report seeds at every size (ViT-Ti's LP-FT config is `best`).
FINAL_SOURCE = {
    "best": "s4_last1",
    "fast": "s4_last1",
    "naive_full": "s0_full",
    "lp_vitti": "s3_lp_only",
    "lpft_vits": "s5_vits_last4_crop1",
    "lp_vits": "s6_vits_lp_only_crop1",
    "lpft_vitb": "s4_vitb_last4",
    "lp_vitb": "s4_vitb_lp_only",
}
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
