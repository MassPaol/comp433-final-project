"""FinetuneMethod on timm's tiny test ViT (pretrained=False: no download, CPU only)."""
import numpy as np
import pytest
import timm
import torch

from c2.finetune.method import FinetuneMethod, parse_unfreeze, to_input
from c2.frozen_features import backbones as B
from common.method import Method

VIT = "test_vit.r160_in1k"   # 6 blocks, width 64, 160 px input


def toy_data(n=16, seed=0):
    """Two classes that differ in brightness."""
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    X = rng.integers(0, 120, size=(n, 32, 32, 3)).astype(np.uint8)
    X[y == 1] += 120
    return X, y


def make(**kw):
    base = {"backbone": VIT, "pretrained": False, "epochs": 2, "batch_size": 8, "device": "cpu"}
    return FinetuneMethod(**{**base, **kw})


def test_is_a_method():
    assert issubclass(FinetuneMethod, Method)


def test_parse_unfreeze():
    assert parse_unfreeze("head", 12) == 0
    assert parse_unfreeze("last4", 12) == 4
    assert parse_unfreeze("full", 12) == -1
    for bad in ["last0", "last13", "all", "last"]:
        with pytest.raises(ValueError):
            parse_unfreeze(bad, 12)


def test_bad_configs_fail_at_construction():
    with pytest.raises(ValueError):
        make(lp="probe")
    with pytest.raises(ValueError):
        make(aug={"flips": True})
    with pytest.raises(ValueError):   # the cache needs a fixed frozen-prefix input
        make(unfreeze="last2", cache_prefix=True, aug={"crop": 4})
    with pytest.raises(ValueError):
        make(unfreeze="full", cache_prefix=True)


@pytest.mark.parametrize("aug", [{}, {"flip": True}, {"flip": True, "crop": 4, "mixup": 1.0}])
@pytest.mark.parametrize("unfreeze", ["head", "last2", "full"])
def test_fit_predict_shapes(aug, unfreeze):
    X, y = toy_data()
    m = make(unfreeze=unfreeze, aug=aug).fit(X, y)
    pred = m.predict(X)
    assert pred.shape == (len(X),) and pred.dtype == np.int64
    assert set(np.unique(pred)) <= {0, 1}
    assert m.steps_ == 2 * 2 and len(m.history_) == 2
    assert np.allclose(m.last_probs_.sum(1), 1, atol=1e-5)
    notes = m.extra_notes()
    assert set(notes) == {"load_s", "lp_s", "steps"}


def test_only_the_chosen_parts_train():
    X, y = toy_data()
    head = make(unfreeze="head").fit(X, y)
    assert head.n_trainable_params() == 64 * 2 + 2
    last2 = make(unfreeze="last2").fit(X, y)
    trained = {n for n, p in last2.model_.named_parameters() if p.requires_grad}
    assert any(n.startswith("blocks.5.") for n in trained)
    assert any(n.startswith("blocks.4.") for n in trained)
    assert not any(n.startswith(("blocks.3.", "patch_embed", "pos_embed", "cls_token"))
                   for n in trained)
    full = make(unfreeze="full").fit(X, y)
    assert full.n_trainable_params() == sum(p.numel() for p in full.model_.parameters())


def test_frozen_weights_do_not_change():
    X, y = toy_data()
    torch.manual_seed(0)
    ref = timm.create_model(VIT, pretrained=False, num_classes=2)
    m = make(unfreeze="last1").fit(X, y)
    # Same seed -> same init; block 0 is frozen so it must be bit-identical after training.
    assert torch.equal(m.model_.blocks[0].attn.qkv.weight, ref.blocks[0].attn.qkv.weight)
    assert not torch.equal(m.model_.blocks[5].attn.qkv.weight, ref.blocks[5].attn.qkv.weight)


def test_param_groups_layerwise_decay_and_no_wd():
    m = make(unfreeze="full", lr_backbone=1.0, lr_head=10.0, llrd=0.5, weight_decay=0.05)
    model = m._build()
    lrs, wd_of = {}, {}
    for g in m._param_groups(model):
        for p in g["params"]:
            lrs[id(p)], wd_of[id(p)] = g["lr"], g["weight_decay"]
    named = dict(model.named_parameters())
    assert lrs[id(named["head.weight"])] == 10.0
    assert lrs[id(named["blocks.5.attn.qkv.weight"])] == 1.0
    assert lrs[id(named["blocks.0.attn.qkv.weight"])] == 0.5 ** 5
    assert lrs[id(named["patch_embed.proj.weight"])] == 0.5 ** 6
    assert wd_of[id(named["blocks.0.attn.qkv.weight"])] == 0.05
    for name in ["blocks.0.attn.qkv.bias", "norm.weight", "pos_embed", "cls_token"]:
        assert wd_of[id(named[name])] == 0.0


def test_to_input_matches_frozen_features_preprocess():
    X, _ = toy_data()
    cfg = timm.data.resolve_model_data_config(timm.create_model(VIT, pretrained=False))
    ref = B.preprocess(X, cfg, "cpu")
    x = torch.from_numpy(X).permute(0, 3, 1, 2).float()
    assert torch.allclose(to_input(x, cfg), ref, atol=1e-5)
    # Augmenter with mean 0 / std 1 returns x / 255; the method scales it back.
    assert torch.allclose(to_input(x / 255.0 * 255.0, cfg), ref, atol=1e-5)


def test_lp_lr_head_reproduces_logistic_regression():
    X, y = toy_data()
    m = make(unfreeze="head", lp="lr", lp_C=1.0, epochs=0).fit(X, y)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    xin = m._inputs(torch.from_numpy(X).permute(0, 3, 1, 2))
    Z = m._prelogits(m.model_, xin).numpy().astype(np.float64)
    Zs = StandardScaler().fit_transform(Z)
    clf = LogisticRegression(C=1.0, max_iter=5000).fit(Zs, y)
    logits = m.model_.head(torch.as_tensor(Z, dtype=torch.float32)).detach().numpy()
    assert np.allclose(logits[:, 1] - logits[:, 0], clf.decision_function(Zs), atol=1e-3)
    assert m.lp_s_ > 0


def test_lp_sgd_runs():
    X, y = toy_data()
    m = make(unfreeze="last1", lp="sgd", lp_epochs=3).fit(X, y)
    assert m.lp_s_ > 0 and m.predict(X).shape == (len(X),)


@pytest.mark.parametrize("flip", [False, True])
def test_cached_prefix_equals_full_forward(flip):
    X, y = toy_data()
    aug = {"flip": True} if flip else {}
    a = make(unfreeze="last2", aug=aug, cache_prefix=False).fit(X, y)
    b = make(unfreeze="last2", aug=aug, cache_prefix=True).fit(X, y)
    assert np.allclose(a.history_, b.history_, atol=1e-5)
    assert np.allclose(a.predict_proba(X), b.predict_proba(X), atol=1e-5)


def test_same_seed_same_predictions():
    X, y = toy_data()
    aug = {"flip": True, "crop": 4, "randaugment": {"n": 2, "m": 9}, "mixup": 1.0}
    p1 = make(aug=aug, seed=3).fit(X, y).predict_proba(X)
    p2 = make(aug=aug, seed=3).fit(X, y).predict_proba(X)
    assert np.array_equal(p1, p2)


def test_tta_flip_averages_both_views():
    X, y = toy_data()
    m = make(unfreeze="head").fit(X, y)
    p = m.predict_proba(X)
    m.tta_flip = True
    p_tta = m.predict_proba(X)
    m.tta_flip = False
    p_flip = m.predict_proba(X[:, :, ::-1])
    assert np.allclose(p_tta, (p + p_flip) / 2, atol=1e-5)
