"""Train RF + MLP ensemble on extracted landmarks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ensemble import build_models, save_ensemble
from src.features import CLASSES, FEAT_DIM


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--npz", type=Path, default=ROOT / "data" / "landmarks.npz")
    p.add_argument("--out", type=Path, default=ROOT / "models" / "ensemble.joblib")
    p.add_argument(
        "--allow-word-level",
        action="store_true",
        help="reproduce the original frame-level WLASL run (leaky; see CLAUDE.md)",
    )
    args = p.parse_args()

    blob = np.load(args.npz, allow_pickle=True)
    x = blob["x"].astype(np.float32)
    y_raw = blob["y"].astype(str)
    if x.shape[1] != FEAT_DIM:
        raise SystemExit(f"expected {FEAT_DIM} features, got {x.shape}")

    classes = sorted(list(set(y_raw)))
    if len(classes) > 100 and not args.allow_word_level:
        raise SystemExit(
            f"{args.npz} looks like word-level data ({len(classes)} classes of "
            f"single frames).\n"
            "This trainer classifies ONE FRAME at a time, which cannot represent a "
            "word-level sign (handshape + location + movement), and it splits over "
            "frames, which leaks near-duplicate frames of each test video into "
            "training.\n"
            "Use the clip pipeline instead:\n"
            "  bash scripts/extract_words.sh && bash scripts/train_words.sh\n"
            "Pass --allow-word-level only to reproduce the original (leaky) numbers."
        )
    le = LabelEncoder()
    le.fit(classes)
    y = le.transform(y_raw)

    try:
        x_tr, x_te, y_tr, y_te = train_test_split(
            x, y, test_size=0.15, random_state=42, stratify=y
        )
    except ValueError:
        x_tr, x_te, y_tr, y_te = train_test_split(
            x, y, test_size=0.15, random_state=42
        )
    rf, nn = build_models(n_classes=len(classes))
    print(f"training Random Forest (samples={len(x_tr)}, classes={len(classes)})…", flush=True)
    rf.fit(x_tr, y_tr)

    print("training MLP…", flush=True)
    nn.fit(x_tr, y_tr)

    names = list(le.classes_)
    
    def align_proba(model, x_data, total_classes):
        p_raw = model.predict_proba(x_data)
        if p_raw.shape[1] == total_classes:
            return p_raw
        p_full = np.zeros((len(x_data), total_classes), dtype=np.float32)
        for idx, cls in enumerate(model.classes_):
            p_full[:, cls] = p_raw[:, idx]
        return p_full

    p_rf = align_proba(rf, x_te, len(classes))
    p_nn = align_proba(nn, x_te, len(classes))
    p_te = 0.4 * p_rf + 0.6 * p_nn
    y_hat = p_te.argmax(axis=1)
    acc = accuracy_score(y_te, y_hat)
    print(f"ensemble test accuracy: {acc:.4f}", flush=True)
    print(classification_report(y_te, y_hat, target_names=names, zero_division=0))

    save_ensemble(args.out, rf, nn, names)
    meta = args.out.with_suffix(".json")
    meta.write_text(json.dumps({"classes": names, "test_accuracy": acc, "n": int(len(y))}, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
