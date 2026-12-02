# C2: Fine-tuning a pretrained ViT

**Owner:** Ryan

## What this is
An ImageNet-pretrained Vision Transformer (timm's AugReg ViT-Ti/16, and ViT-S/16 and ViT-B/16 for the
size comparison) gets a new 2-class head and is **fine-tuned**: some or all of its transformer blocks
are trained on the 100 training images, not only the head. Images are upsampled from 32 to 224 px with
each checkpoint's own preprocessing, on the GPU.

With 100 images, naive fine-tuning (every weight at the same learning rate, a random head) is worse than
leaving the backbone frozen. The recipe that fixes it is **LP-FT** (Kumar et al. 2022):
1. Fit a logistic-regression head on the frozen features. This is the linear probe (LP).
2. Fine-tune the last few blocks and that head together, at a low learning rate (AdamW, warmup + cosine).

The frozen blocks are run once and cached, so each epoch only runs the trained blocks. 7 stages tune
the unfreezing depth, the learning rates, LP-FT, layer-wise LR decay, augmentation and regularization,
the number of epochs, test-time augmentation, the backbone size and the crop. Each stage's reasoning is in
the comment above it in `configs.py`.

Head-only configs (`unfreeze="head"`) are **controls**: they train no backbone weight. They are
ranked next to the fine-tuning configs but never picked as `best` / `fast`.

## Pretrained checkpoints
None of them saw CIFAR-10 (C2 rule). The weights are downloaded once from the Hugging Face hub, in an
untimed warm-up. Inside the timed `fit` they are read from the local file.

| key | timm checkpoint | params | pretraining data | model card |
|---|---|---|---|---|
| `vitti` | `vit_tiny_patch16_224.augreg_in21k_ft_in1k` | 5.5 M | ImageNet-21k, fine-tuned on ImageNet-1k | [link](https://huggingface.co/timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k) |
| `vits` | `vit_small_patch16_224.augreg_in21k_ft_in1k` | 21.7 M | ImageNet-21k, fine-tuned on ImageNet-1k | [link](https://huggingface.co/timm/vit_small_patch16_224.augreg_in21k_ft_in1k) |
| `vitb` | `vit_base_patch16_224.augreg_in21k_ft_in1k` | 85.8 M | ImageNet-21k, fine-tuned on ImageNet-1k | [link](https://huggingface.co/timm/vit_base_patch16_224.augreg_in21k_ft_in1k) |

The same checkpoints and loader as `c2/frozen_features` (`backbones.py`), so LP-only here equals
Massimo's logistic-regression head per seed.

## Tuning stages
All stages run on the tuning seeds 0–4, 2 independent runs (reps) per (config, seed), on a Colab T4.

| stage | question | outcome |
|---|---|---|
| S0 | Does the pipeline work? Frozen head (testbed recipe) vs naive full fine-tune | head 98.76%; naive full fine-tune −0.41 pp |
| S1 | How many blocks to train × backbone LR | last 4 at LR 1e-4 +0.21 pp; full model best at a low LR |
| S2 | LP-FT, layer-wise LR decay, epochs, batch size | LP (logistic regression) → fine-tune: +0.63 to +0.69 pp, 5/5 pairs |
| S3 | LP alone (control), LP strength, LR, epochs; flip, crop, RandAugment, mixup, label smoothing, drop-path one at a time | nothing on top of LP-FT helps; LP alone gives most of the gain on these easy pairs |
| S4 | Cached frozen blocks, 5 epochs, fewer trained blocks, flip TTA, ViT-S / ViT-B with LP-only controls | LP → last block: same accuracy in 0.58 s |
| S5 | The whole image (`crop_pct` 1.0) per size; last checks | the whole image helps ViT-S only (+0.16 pp) |
| S6 | ViT-S LP-only control on the whole image (for the report run) | — |

## Files
| file | what it does |
|---|---|
| `method.py` | `FinetuneMethod`: GPU preprocessing → optional LP (logistic regression folded into the 2-class head) → fine-tuning of the head + last k blocks (separate head / backbone LRs, layer-wise LR decay, class-balanced batches, fp16 autocast, optional cached frozen prefix and augmentation at 32 px) → optional flip TTA |
| `configs.py` | every config of every stage, `CONTROLS`, and `FINAL` (the report-run configs) |
| `run.py` | runs configs × seeds × reps through `common.harness.run`; resumable; untimed warm-up per config; writes val log-loss and error counts to a local-only diagnostics file |
| `select.py` | ranks configs (reps averaged within each seed first), applies the team's best/fast rule over the non-control configs, paired comparisons (`--pair A B`) |
| `curves.py` | per-epoch train loss / val accuracy / val log-loss, **tuning seeds only** (refuses report seeds) |
| `figures.py` | report figures → `report/figures/c2_finetune_*` |

## Setup (local, CPU is enough for the tests)
```bash
pip install -e . -r requirements.txt pytest       # plus torch/torchvision (see the top-level README)
python -m pytest tests/test_finetune_method.py tests/test_finetune_configs.py -q   # tiny timm test ViT, no download
```

## Running
```bash
python -m c2.finetune.run --stage s4 --seeds tune --hw colab-t4             # one tuning stage
python -m c2.finetune.select --hw colab-t4 --stage s4                       # summary + best/fast rule
python -m c2.finetune.select --hw colab-t4 --pair s2_last4_lplr s3_lp_only  # paired comparison
python -m c2.finetune.curves --hw colab-t4                                  # training curves
python -m c2.finetune.figures --hw colab-t4                                 # figures
```
**All reported numbers come from a Colab T4**, through
[`notebooks/ryan/c2_finetune.ipynb`](../../notebooks/ryan/c2_finetune.ipynb). The notebook does the following:
1. Runs a GPU smoke test.
2. Runs every stage in `configs.py`.
3. Records the curves.
4. Prints the summaries.
5. Runs every `FINAL` config on the report seeds.

`hw=colab-t4` rows go to `results/ryan.csv` and `results/ryan_c2_curves.csv` (committed). Rows with any
other hardware tag go to the git-ignored `results/local/`.

**Timing.** Train time is the whole `fit`:
- loading the backbone from local disk (`load_s` in the row's notes);
- the LP: features of the 100 images + logistic regression (`lp_s`);
- the frozen-prefix cache;
- every fine-tuning step (`steps`).

Inference time is `predict` on the 700 validation images (with flip TTA, if used).

## Reproduce the reported numbers
```bash
python -m c2.finetune.run --config best fast naive_full lp_vitti lpft_vits lp_vits lpft_vitb lp_vitb \
    --seeds report --hw colab-t4 --results-dir <empty folder>
python -m c2.finetune.select --hw colab-t4 --seeds report --results <empty folder>/ryan.csv --pair best lp_vitti
```
Runs already in the results file are skipped, so point `--results-dir` at an empty folder (about 10 minutes
on a T4, mostly ViT-B). GPU training isn't bit-reproducible, so expect run-to-run noise of about 0.1–0.3 pp
per pair.

## Configs
`best` and `fast` were chosen by the team rule (`python -m c2.finetune.select --hw colab-t4`) over every
fine-tuning config on the tuning seeds. They run once on report seeds 10–19 on a Colab T4. Every tuning
config was within 0.5 pp of the top one (ViT-S, 99.70%), so the rule picked the fastest config for both:
`best` = `fast`.

The per-size rows were also fixed on the tuning seeds, before the report run: the top LP-FT config at
each size, and an LP-only control with the same backbone and preprocessing.

Accuracy is mean ± std over the 10 class pairs; times are per problem instance.

| config_id | description | accuracy (report seeds) | cat–dog | train time | inference time | trainable params |
|---|---|---|---|---|---|---|
| best = fast (`s4_last1`) | ViT-Ti; LP (logistic regression, C = 0.01, z-scored features) → fine-tune the last block + head, AdamW LR 1e-4, wd 0.05, warmup 10% + cosine, 5 epochs, batch 32, no augmentation; frozen blocks cached | 97.70 ± 3.41% | 88.0% | 0.39 / 0.30 s | 0.28 s | 446 k |
| `naive_full` (`s0_full`) | ViT-Ti; random head, every weight at AdamW LR 1e-4, 10 epochs | 95.70 ± 5.38% | 80.1% | 1.58 s | 0.28 s | 5.5 M |
| `lp_vitti` (`s3_lp_only`) | ViT-Ti; LP only (control) | 97.33 ± 3.96% | 86.0% | 0.22 s | 0.29 s | 386 |
| `lpft_vits` (`s5_vits_last4_crop1`) | ViT-S, whole image; LP → last 4 blocks, 5 epochs | **99.10 ± 2.14%** | **92.7%** | 1.07 s | 0.58 s | 7.1 M |
| `lp_vits` (`s6_vits_lp_only_crop1`) | ViT-S, whole image; LP only (control) | 98.66 ± 2.52% | 91.3% | 0.52 s | 0.59 s | 770 |
| `lpft_vitb` (`s4_vitb_last4`) | ViT-B; LP → last 4 blocks, 5 epochs | 99.06 ± 2.13% | 92.7% | 3.19 s | 1.64 s | 28.4 M |
| `lp_vitb` (`s4_vitb_lp_only`) | ViT-B; LP only (control) | 98.83 ± 2.12% | 92.6% | 1.86 s | 1.67 s | 1.5 k |

Paired on the report seeds (wins / pairs, Wilcoxon signed-rank):
- **Fine-tuning vs LP only, same backbone and preprocessing:**
  - ViT-Ti: +0.37 pp (7/10, p = 0.02);
  - ViT-S: +0.44 pp (7/10, no losses, p = 0.02);
  - ViT-B: +0.23 pp (7/10, p = 0.04).
- **`best` vs the naive full fine-tune:** +2.00 pp (10/10, p = 0.002).
- **`lpft_vits` vs frozen-features `best`** (same backbone and crop): +0.41 pp (7/10, no losses, p = 0.02).
- **`best` vs frozen-features `fast`:** +0.37 pp (7/10).
- **`best` vs PEFT LoRA r2** (same ViT-Ti): +0.56 pp (7/10).

**Preprocessing deviation in `lpft_vits` / `lp_vits`.** They skip the checkpoint's center crop
(`crop_pct = 1.0`: the 32 px image is resized straight to 224 px), the same deviation as frozen-features
`best`. The crop was tested as a labelled variant (S5), and it helped only ViT-S on the tuning seeds. Every
other config uses the checkpoint's preprocessing unchanged.
