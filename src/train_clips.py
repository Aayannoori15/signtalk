"""Train and honestly evaluate word-level sign models on a clip dataset.

Two models are trained on the same held-out split so the comparison is fair.
The split itself comes from the dataset and is named in the metrics: WLASL is
video-disjoint, ASL Signs is participant-disjoint (held-out signers).

  baseline  the paper's 0.4*RF + 0.6*MLP ensemble, fed a pooled clip descriptor
            instead of a single frame (plus the feature scaling the MLP always
            needed)
  temporal  BiGRU + attention pooling over the frame sequence

Everything is reported at VIDEO level on clips whose frames were never seen in
training. Numbers from a frame-level random split are not comparable to these
and must not be quoted next to them; run ``src/eval_leakage.py`` to see the
size of that gap.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.augment import augment
from src.features import feature_stats, pool_clip_features, with_velocity


def load_clips_npz(path: Path):
    blob = np.load(path, allow_pickle=True)
    x = blob["x"].astype(np.float32)
    y = blob["y"].astype(str)
    split = blob["split"].astype(str)
    vids = blob["video_id"].astype(str)
    classes = sorted(set(y.tolist()))
    idx = {c: i for i, c in enumerate(classes)}
    yi = np.array([idx[v] for v in y], np.int64)
    return x, yi, split, vids, classes, blob


def topk_acc(prob: np.ndarray, y: np.ndarray, k: int) -> float:
    if prob.shape[1] < k:
        k = prob.shape[1]
    top = np.argsort(-prob, axis=1)[:, :k]
    return float(np.mean([y[i] in top[i] for i in range(len(y))]))


# --------------------------------------------------------------------------
# baseline: pooled features + RF/MLP ensemble
# --------------------------------------------------------------------------
def train_baseline(x, y, split, classes, out_dir: Path, seed: int = 42):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    tr = np.isin(split, ["train", "val"])
    te = split == "test"
    feats = np.stack([pool_clip_features(c) for c in x])

    n_classes = len(classes)
    rf = RandomForestClassifier(
        n_estimators=600,
        max_depth=None,
        min_samples_leaf=1,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(512, 256),
            activation="relu",
            solver="adam",
            alpha=3e-3,
            batch_size=64,
            learning_rate_init=1e-3,
            max_iter=400,
            early_stopping=True,
            n_iter_no_change=25,
            validation_fraction=0.12,
            random_state=seed,
        ),
    )
    t0 = time.perf_counter()
    rf.fit(feats[tr], y[tr])
    mlp.fit(feats[tr], y[tr])
    train_s = time.perf_counter() - t0

    def full(model, xs):
        p = model.predict_proba(xs)
        out = np.zeros((len(xs), n_classes), np.float32)
        out[:, model.classes_ if hasattr(model, "classes_") else np.arange(p.shape[1])] = p
        return out

    p_rf, p_nn = full(rf, feats[te]), full(mlp, feats[te])
    prob = 0.4 * p_rf + 0.6 * p_nn
    res = {
        "top1": topk_acc(prob, y[te], 1),
        "top5": topk_acc(prob, y[te], 5),
        "top1_rf_only": topk_acc(p_rf, y[te], 1),
        "top1_mlp_only": topk_acc(p_nn, y[te], 1),
        "train_seconds": round(train_s, 1),
        "n_test": int(te.sum()),
    }
    import joblib

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"rf": rf, "nn": mlp, "classes": classes, "kind": "clip_ensemble"},
        out_dir / "clip_ensemble.joblib",
    )
    return res


# --------------------------------------------------------------------------
# temporal: BiGRU
# --------------------------------------------------------------------------
def train_temporal(
    x, y, split, classes, out_dir: Path, epochs: int, seed: int = 42,
    device: str | None = None, use_augment: bool = True,
):
    import torch
    from torch import nn

    from src.models.temporal import SignGRU, pick_device

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device) if device else pick_device()

    tr, va, te = split == "train", split == "val", split == "test"
    if va.sum() == 0:
        # Never fall back to the test split: early stopping on test is model
        # selection on test, which is the same class of leak this rewrite exists
        # to remove. Carve the validation set out of train instead.
        tr_idx = np.flatnonzero(tr)
        holdout = np.random.default_rng(seed).permutation(tr_idx)[: max(1, len(tr_idx) // 8)]
        va = np.zeros_like(tr)
        va[holdout] = True
        tr = tr & ~va

    mu, sd = feature_stats(x[tr])

    def prep(batch: np.ndarray) -> torch.Tensor:
        z = (batch - mu) / sd
        return torch.from_numpy(with_velocity(z).astype(np.float32)).to(dev)

    in_dim = x.shape[-1] * 2
    model = SignGRU(in_dim, len(classes)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=2e-3, total_steps=epochs * max(1, int(tr.sum()) // 32 + 1)
    )
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)

    x_tr, y_tr = x[tr], y[tr]
    y_tr_t = torch.from_numpy(y_tr).to(dev)
    best, best_state, best_epoch = -1.0, None, -1
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(x_tr))
        for i in range(0, len(order), 32):
            sel = order[i : i + 32]
            batch = (
                np.stack([augment(x_tr[j], rng) for j in sel]) if use_augment else x_tr[sel]
            )
            opt.zero_grad()
            out = model(prep(batch))
            loss = lossf(out, y_tr_t[torch.from_numpy(sel).to(dev)])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if sched.last_epoch < sched.total_steps - 1:
                sched.step()

        model.eval()
        with torch.no_grad():
            pv = model(prep(x[va])).softmax(-1).cpu().numpy()
        acc = topk_acc(pv, y[va], 1)
        if acc > best:
            best, best_epoch = acc, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (ep + 1) % 10 == 0:
            print(f"  epoch {ep+1:>3}  val top1 {acc:.3f}  (best {best:.3f})", flush=True)

    train_s = time.perf_counter() - t0
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        # test-time mirror averaging: cheap and consistent with the augmentation
        from src.features import mirror_clip

        p1 = model(prep(x[te])).softmax(-1).cpu().numpy()
        p2 = model(prep(mirror_clip(x[te]))).softmax(-1).cpu().numpy()
    prob = (p1 + p2) / 2

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": classes,
            "mu": mu,
            "sd": sd,
            "in_dim": in_dim,
            "clip_len": int(x.shape[1]),
        },
        out_dir / "sign_gru.pt",
    )
    return {
        "top1": topk_acc(prob, y[te], 1),
        "top5": topk_acc(prob, y[te], 5),
        "top1_no_tta": topk_acc(p1, y[te], 1),
        "val_top1": best,
        "best_epoch": best_epoch,
        "device": str(dev),
        "train_seconds": round(train_s, 1),
        "n_test": int(te.sum()),
        "params": sum(p.numel() for p in model.parameters()),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", type=Path, default=ROOT / "data" / "wlasl100_clips.npz")
    p.add_argument("--out", type=Path, default=ROOT / "models")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument(
        "--device",
        default=None,
        help="cpu / mps / cuda. Default picks the accelerator, but this model is "
        "small enough that cpu is often faster — benchmark before assuming.",
    )
    p.add_argument(
        "--no-augment",
        action="store_true",
        help="train the temporal model on clean clips (ablation baseline)",
    )
    p.add_argument("--skip-baseline", action="store_true")
    p.add_argument("--skip-temporal", action="store_true")
    args = p.parse_args()

    x, y, split, vids, classes, blob = load_clips_npz(args.npz)
    print(f"{len(x)} clips, {len(classes)} glosses, shape {x.shape}")
    for name in ("train", "val", "test"):
        print(f"  {name:<5} {(split == name).sum()}")
    chance = 1.0 / len(classes)
    print(f"  chance top1 = {chance:.4f}\n")

    report = {
        "dataset": str(args.npz.name),
        "n_clips": int(len(x)),
        "n_classes": len(classes),
        "clip_len": int(x.shape[1]),
        "frame_dim": int(x.shape[2]),
        # Read from the npz rather than hardcoded: this file now trains on two
        # datasets with DIFFERENT protocols (WLASL is video-disjoint, ASL Signs
        # is participant-disjoint), and CLAUDE.md forbids reporting a number
        # without naming the protocol it came from.
        "split": str(blob["protocol"]) if "protocol" in blob else
                 "video-disjoint, gloss-stratified",
        "chance_top1": chance,
    }

    if not args.skip_baseline:
        print("training pooled RF + MLP ensemble baseline…", flush=True)
        report["baseline_ensemble"] = train_baseline(x, y, split, classes, args.out)
        print("  ", report["baseline_ensemble"], "\n", flush=True)

    if not args.skip_temporal:
        print("training temporal BiGRU…", flush=True)
        report["temporal_gru"] = train_temporal(
            x, y, split, classes, args.out, args.epochs,
            device=args.device, use_augment=not args.no_augment,
        )
        report["temporal_gru"]["augmentation"] = not args.no_augment
        print("  ", report["temporal_gru"], "\n", flush=True)

    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nwrote {args.out / 'metrics.json'}")


if __name__ == "__main__":
    main()
