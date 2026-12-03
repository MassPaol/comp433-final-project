"""Fine-tuning an ImageNet-pretrained ViT on the 100 training images, as one `Method`.

The checkpoint (default: the testbed's ViT-Ti/16, AugReg, ImageNet-21k -> ImageNet-1k; never
CIFAR-10) gets a new 2-class head. Then the last `k` transformer blocks (or the whole network)
are trained together with the head.

fit:
  1. Load the checkpoint from a local weights file. The file is downloaded once, outside the
     timed fit (`c2.frozen_features.backbones.weights_file`).
  2. Optional LP (the linear-probe half of LP-FT, Kumar et al. 2022): fit the head first on frozen
     features, by logistic regression ("lr") or a few AdamW epochs ("sgd").
  3. Train for exactly `epochs` x ceil(N / batch_size) steps: AdamW, separate head and backbone
     learning rates, optional layer-wise LR decay, linear warmup + cosine (or constant), fp16 autocast on CUDA.
predict: the checkpoint's own eval preprocessing, softmax, optionally averaged with the mirror
  image (flip TTA).

Preprocessing is the checkpoint's own (timm data config): resize the 32 px image to
floor(224 / crop_pct) with its interpolation, round to 8 bits, center crop 224, normalize. That is
the same math as `backbones.preprocess`, done on the GPU. Training augmentation runs on the 32 px
images *before* that upsampling (common.augment.Augmenter: RandAugment, crop, flip, Cutout,
mixup/CutMix). All CIFAR detail is 32 px, so this is the same augmentation as at 224, on ~50x
fewer pixels.

Two training paths give the same result for the same inputs:
  * per-batch: augment at 32 px -> upsample -> full forward. Used whenever any augmentation
    other than flip is on.
  * precomputed (aug is {} or flip only): the 100 images are upsampled once, and a flip is a
    flip of the 224 px tensor (resize and center crop are mirror-symmetric). With
    `cache_prefix=True` and `unfreeze="last<k>"`, the frozen first blocks run once on the
    image and its mirror, and training runs only the last k blocks on the cached tokens.

Nothing here looks at validation data. The number of steps is fixed by the config.
"""
import math
import re

import numpy as np
import timm
import torch
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as TF

from c1.cnn.method import balanced_batches, lr_factor
from c2.frozen_features import backbones as B
from common.augment import Augmenter
from common.method import Method
from common.timing import Timer

LP_MODES = ("none", "lr", "sgd")
SCHEDULES = ("cosine", "constant")  # constant = the testbed's head recipe
FLIP_ONLY = ({}, {"flip": False}, {"flip": True})


def parse_unfreeze(unfreeze, depth):
    """"head" -> 0 trained blocks, "last<k>" -> k, "full" -> every block plus the embeddings (-1)."""
    if unfreeze == "head":
        return 0
    if unfreeze == "full":
        return -1
    m = re.fullmatch(r"last(\d+)", str(unfreeze))
    if not m or not 1 <= int(m.group(1)) <= depth:
        raise ValueError(f"unfreeze must be 'head', 'full' or 'last<k>' with 1 <= k <= {depth}, "
                         f"got {unfreeze!r}")
    return int(m.group(1))


def to_input(x255, cfg, crop_pct=None):
    """Float (N, 3, 32, 32) in 0..255 -> the checkpoint's model input (N, 3, S, S).

    The same steps as `backbones.preprocess` (timm's eval transform): resize to
    floor(S / crop_pct) with the checkpoint's interpolation, clamp and round to 8 bits as PIL
    does, center crop S, normalize with its mean/std.
    """
    size = cfg["input_size"][-1]
    crop = cfg["crop_pct"] if crop_pct is None else crop_pct
    scale = math.floor(size / crop)
    interp = {"bicubic": InterpolationMode.BICUBIC,
              "bilinear": InterpolationMode.BILINEAR}[cfg["interpolation"]]
    x = TF.resize(x255, [scale, scale], interpolation=interp, antialias=True)
    x = x.round().clamp(0, 255) / 255.0
    x = TF.center_crop(x, [size, size])
    return TF.normalize(x, list(cfg["mean"]), list(cfg["std"]))


class FinetuneMethod(Method):
    name = "finetune"

    def __init__(self, backbone="vitti", unfreeze="full", lp="none", lp_C=0.01, lp_epochs=10,
                 lr_head=1e-3, lr_backbone=1e-4, llrd=1.0, weight_decay=0.05, epochs=10,
                 batch_size=32, warmup=0.1, schedule="cosine", aug=None, label_smoothing=0.0,
                 drop_path=0.0, tta_flip=False, cache_prefix=False, crop_pct=None,
                 pretrained=True, seed=0, amp=True, device=None):
        super().__init__(backbone=backbone, unfreeze=unfreeze, lp=lp, lp_C=lp_C,
                         lp_epochs=lp_epochs, lr_head=lr_head, lr_backbone=lr_backbone, llrd=llrd,
                         weight_decay=weight_decay, epochs=epochs, batch_size=batch_size,
                         warmup=warmup, schedule=schedule, aug=aug,
                         label_smoothing=label_smoothing, drop_path=drop_path, tta_flip=tta_flip, cache_prefix=cache_prefix,
                         crop_pct=crop_pct, pretrained=pretrained, seed=seed, amp=amp)
        if lp not in LP_MODES:
            raise ValueError(f"lp must be one of {LP_MODES}, got {lp!r}")
        self.timm_name = B.resolve(backbone)
        self.unfreeze = unfreeze
        self.lp = lp
        self.lp_C = float(lp_C)
        self.lp_epochs = int(lp_epochs)
        self.lr_head = float(lr_head)
        self.lr_backbone = float(lr_backbone)
        self.llrd = float(llrd)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.warmup = float(warmup)
        if schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
        self.schedule = schedule
        self.aug = dict(aug or {})
        Augmenter(self.aug)  # fail fast on a bad augmentation config
        self.precomputed = self.aug in FLIP_ONLY
        self.flip = bool(self.aug.get("flip", False))
        self.label_smoothing = float(label_smoothing)
        self.drop_path = float(drop_path)
        self.tta_flip = bool(tta_flip)
        self.cache_prefix = bool(cache_prefix)
        self.crop_pct = crop_pct
        self.pretrained = bool(pretrained)
        self.seed = int(seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.amp = bool(amp) and self.device.type == "cuda"
        if self.cache_prefix and not self.precomputed:
            raise ValueError("cache_prefix needs aug {} or {'flip': True}: other augmentations "
                             "change the frozen blocks' input every step")
        if self.cache_prefix and not str(unfreeze).startswith("last"):
            raise ValueError("cache_prefix needs unfreeze='last<k>'")

    # ---- model ---------------------------------------------------------------
    def _build(self):
        kw = {"pretrained": self.pretrained, "num_classes": 2, "drop_path_rate": self.drop_path}
        if self.pretrained:
            # Local file (downloaded before timing). custom_load=False: the hub's safetensors
            # need timm's normal state-dict loader, which also drops the 1000-class head.
            kw["pretrained_cfg_overlay"] = {"file": B.weights_file(self.timm_name),
                                            "custom_load": False}
        model = timm.create_model(self.timm_name, **kw)
        self.cfg_ = timm.data.resolve_model_data_config(model)
        depth = len(model.blocks)
        self.k_ = parse_unfreeze(self.unfreeze, depth)
        self.n_frozen_blocks_ = 0 if self.k_ < 0 else depth - self.k_
        model.requires_grad_(self.k_ < 0)
        trained = [model.head]
        if self.k_ != 0:
            trained += [model.norm, model.fc_norm, *model.blocks[self.n_frozen_blocks_:]]
        for m in trained:
            m.requires_grad_(True)
        self.trained_modules_ = trained
        return model.to(self.device)

    def _set_train_mode(self, model):
        """Trained parts in train mode; frozen parts stay in eval mode (no dropout / drop-path)."""
        if self.k_ < 0:
            model.train()
            return
        model.eval()
        for m in self.trained_modules_:
            m.train()

    def _param_groups(self, model):
        """AdamW groups: head at lr_head; block i at lr_backbone * llrd^(depth-1-i); the
        embeddings one step deeper; final norm at lr_backbone. No weight decay on biases, norm
        weights, the cls token or position embeddings."""
        depth = len(model.blocks)
        skip_wd = set(model.no_weight_decay())
        groups = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("head."):
                lr = self.lr_head
            elif name.startswith("blocks."):
                i = int(name.split(".")[1])
                lr = self.lr_backbone * self.llrd ** (depth - 1 - i)
            elif name.startswith(("norm.", "fc_norm.")):
                lr = self.lr_backbone
            else:  # patch embedding, cls token, position embedding, norm_pre
                lr = self.lr_backbone * self.llrd ** depth
            wd = 0.0 if (p.ndim <= 1 or name in skip_wd) else self.weight_decay
            groups.setdefault((lr, wd), []).append(p)
        return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]

    def _prefix(self, model, x):
        """Patch embedding + position embedding + the frozen first blocks."""
        x = model.patch_embed(x)
        x = model._pos_embed(x)
        x = model.patch_drop(x)
        x = model.norm_pre(x)
        for blk in model.blocks[:self.n_frozen_blocks_]:
            x = blk(x)
        return x

    def _suffix(self, model, tokens):
        """The trained last blocks + final norm + head, on prefix tokens."""
        for blk in model.blocks[self.n_frozen_blocks_:]:
            tokens = blk(tokens)
        return model.forward_head(model.norm(tokens))

    # ---- data ----------------------------------------------------------------
    def _inputs(self, x_uint8):
        """uint8 (N, 3, 32, 32) on device -> model input, in chunks (224 px is large)."""
        return torch.cat([to_input(x_uint8[i:i + 128].float(), self.cfg_, self.crop_pct)
                          for i in range(0, len(x_uint8), 128)])

    @torch.no_grad()
    def _prelogits(self, model, xin):
        model.eval()
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
            return model.forward_head(model.forward_features(xin), pre_logits=True).float()

    # ---- LP ------------------------------------------------------------------
    def _linear_probe(self, model, xin, y):
        """Fit the head on frozen features before fine-tuning (the LP of LP-FT)."""
        views = [xin, xin.flip(3)] if self.flip else [xin]
        Z = torch.cat([self._prelogits(model, v) for v in views])
        yy = y.repeat(len(views))
        head = model.head
        if self.lp == "lr":
            from sklearn.linear_model import LogisticRegression
            Zn = Z.cpu().numpy().astype(np.float64)
            mu, sd = Zn.mean(0), Zn.std(0) + 1e-6
            clf = LogisticRegression(C=self.lp_C, max_iter=5000).fit((Zn - mu) / sd,
                                                                     yy.cpu().numpy())
            # Fold the z-scoring into the weights: logit1 - logit0 = w . (z - mu) / sd + b.
            w = clf.coef_[0] / sd
            b = clf.intercept_[0] - (w * mu).sum()
            W = torch.as_tensor(np.stack([-w / 2, w / 2]), dtype=head.weight.dtype)
            bb = torch.as_tensor([-b / 2, b / 2], dtype=head.bias.dtype)
            with torch.no_grad():
                head.weight.copy_(W)
                head.bias.copy_(bb)
            return
        # "sgd": AdamW on the cached features, the testbed's head recipe.
        gen = torch.Generator().manual_seed(self.seed + 1)
        opt = torch.optim.AdamW(head.parameters(), lr=self.lr_head, weight_decay=0.01)
        for _ in range(self.lp_epochs):
            for idx in balanced_batches(len(Z), self.batch_size, gen):
                idx = idx.to(self.device)
                loss = F.cross_entropy(head(Z[idx]), yy[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

    # ---- Method interface ----------------------------------------------------
    def fit(self, X, y, callback=None):
        """`callback(step, model)` after each epoch is for diagnostics (curves.py) only."""
        torch.manual_seed(self.seed)  # head init, drop-path, RandAugment's global-RNG draws
        with Timer() as t:
            model = self._build()
        self.load_s_ = t.seconds
        x32 = self.to_device(X)
        y = torch.as_tensor(np.asarray(y), dtype=torch.long, device=self.device)
        n = len(y)

        xin = self._inputs(x32) if (self.precomputed or self.lp != "none") else None
        self.lp_s_ = 0.0
        if self.lp != "none":
            with Timer() as t:
                self._linear_probe(model, xin, y)
            self.lp_s_ = t.seconds

        tokens = None
        if self.cache_prefix and self.k_ > 0:
            with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.float16,
                                                 enabled=self.amp):
                model.eval()
                tokens = self._prefix(model, xin).float()
                tokens_flip = self._prefix(model, xin.flip(3)).float() if self.flip else None

        aug = None if self.precomputed else Augmenter(self.aug, mean=(0, 0, 0), std=(1, 1, 1),
                                                      num_classes=2, seed=self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        steps_per_epoch = math.ceil(n / self.batch_size)
        total = self.epochs * steps_per_epoch
        warmup = round(self.warmup * total)
        opt = torch.optim.AdamW(self._param_groups(model))
        if self.schedule == "constant":
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
        else:
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total, warmup))
        scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.steps_ = total
        self.history_ = []

        for epoch in range(self.epochs):
            self._set_train_mode(model)
            loss_sum = 0.0
            for idx in balanced_batches(n, self.batch_size, gen):
                yb_hard = y[idx.to(self.device)]
                if self.precomputed:
                    # Drawn even without flip, so both precomputed paths use the same RNG stream.
                    mask = (torch.rand(len(idx), generator=gen) < 0.5).to(self.device)
                    if not self.flip:
                        mask = torch.zeros_like(mask)
                    yb = F.one_hot(yb_hard, 2).float()
                    idx = idx.to(self.device)
                    if tokens is not None:
                        tb = tokens[idx]
                        if self.flip:
                            tb = torch.where(mask[:, None, None], tokens_flip[idx], tb)
                        forward = lambda: self._suffix(model, tb)
                    else:
                        xb = xin[idx]
                        xb = torch.where(mask[:, None, None, None], xb.flip(3), xb)
                        forward = lambda: model(xb)
                else:
                    xb32, yb = aug(x32[idx.to(self.device)], yb_hard)
                    xb = to_input(xb32 * 255.0, self.cfg_, self.crop_pct)
                    forward = lambda: model(xb)
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                    logits = forward()
                loss = F.cross_entropy(logits.float(), yb, label_smoothing=self.label_smoothing)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                loss_sum += loss.detach() * len(idx)
            self.history_.append(loss_sum)
            if callback is not None:
                callback(epoch, model)
        self.history_ = [float(v) / n for v in self.history_]  # one GPU sync
        self.model_ = model
        return self

    def to_device(self, X):
        """uint8 (N, 32, 32, 3) numpy -> uint8 (N, 3, 32, 32) tensor on the device."""
        return torch.from_numpy(np.ascontiguousarray(X)).permute(0, 3, 1, 2).contiguous().to(self.device)

    def predict_proba(self, X):
        self.last_probs_ = self.probs(self.model_, self.to_device(X)).cpu().numpy()
        return self.last_probs_

    @torch.no_grad()
    def probs(self, model, x32):
        """Softmax (N, 2) of `model` on uint8 images already on the device; leaves it in eval mode."""
        model.eval()
        out = []
        for i in range(0, len(x32), 128):
            xb = to_input(x32[i:i + 128].float(), self.cfg_, self.crop_pct)
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                p = model(xb).float().softmax(1)
                if self.tta_flip:
                    p = (p + model(xb.flip(3)).float().softmax(1)) / 2
            out.append(p)
        return torch.cat(out)

    def predict(self, X):
        return self.predict_proba(X).argmax(1).astype(np.int64)

    def n_trainable_params(self):
        return int(sum(p.numel() for p in self.model_.parameters() if p.requires_grad))

    def extra_notes(self):
        return {"load_s": float(self.load_s_), "lp_s": float(self.lp_s_), "steps": int(self.steps_)}
