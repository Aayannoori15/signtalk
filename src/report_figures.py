"""Report figures: many views of one per-clip table.

Reads `predictions.csv` from `src/dump_predictions.py`, so every figure here is
a different cut of the same inference pass and no two can disagree.

Each figure answers a question the pooled metrics cannot:

  R1  how much does the answer depend on WHICH held-out signer is in front of
      the camera? (participant-disjoint means this spread is the real error bar)
  R2  which signs survive the deployed path, and does training volume explain it?
  R3  what does the model confuse, structurally?
  R4  does confidence separate right from wrong, and where should the gate sit?
  R5  what does the segmenter actually do to the clip?
  R6  how do the two paths differ per sign?
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CSV = ROOT / "models" / "asl50" / "predictions.csv"
FIG = ROOT / "figures"

INK, MUTED, RULE = "#1a1d23", "#6b7382", "#e3e7ee"
GREEN, BLUE, AMBER, RED, GREY = "#1a9c6b", "#3b6fd4", "#d99000", "#c4453f", "#aeb6c2"

sns.set_theme(style="whitegrid", rc={
    "figure.facecolor": "white", "axes.facecolor": "white",
    "grid.color": RULE, "grid.linewidth": .7,
    "axes.edgecolor": "#c9ced8", "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold",
})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    p = FIG / name
    fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {p}")


def r1_participants(df):
    """The spread that a pooled number hides."""
    v = df[df.in_vocab]
    per = (v.groupby("participant")
             .agg(clip_recall=("clip_correct", "mean"),
                  serve_recall=("serve_correct", "mean"),
                  n=("gold", "size"))
             .reset_index()
             
             .sort_values("serve_recall"))
    long = per.melt(id_vars=["participant", "n"], value_vars=["clip_recall", "serve_recall"],
                    var_name="path", value_name="recall")
    long["path"] = long.path.map({"clip_recall": "trimmed clip", "serve_recall": "deployed path"})

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2),
                                  gridspec_kw={"width_ratios": [2.1, 1]})
    sns.barplot(long, x="participant", y="recall", hue="path", ax=ax,
                palette=[BLUE, AMBER], edgecolor="none")
    ax.set_title(f"R1 · Recall by held-out signer (n={len(per)} participants)")
    ax.set_xlabel("participant (held out from training)")
    ax.set_ylabel("recall on vocabulary")
    ax.tick_params(axis="x", rotation=60, labelsize=7)
    ax.legend(frameon=False, fontsize=8, title=None)
    ax.set_ylim(0, 1)

    sns.boxplot(long, x="path", y="recall", ax=ax2, palette=[BLUE, AMBER],
                width=.5, fliersize=3, hue="path", legend=False)
    sns.stripplot(long, x="path", y="recall", ax=ax2, color=INK, size=3.5, alpha=.55)
    ax2.set_title("spread across signers")
    ax2.set_xlabel(""); ax2.set_ylabel("")
    ax2.set_ylim(0, 1)
    for i, path in enumerate(["trimmed clip", "deployed path"]):
        s = long[long.path == path].recall
        ax2.text(i, .04, f"σ={s.std():.3f}\n{s.min():.2f}–{s.max():.2f}",
                 ha="center", fontsize=7.5, color=MUTED)
    save(fig, "r1_participants.png")
    return per


def r2_per_sign(df):
    """Which signs survive, and does training volume explain it?"""
    v = df[df.in_vocab]
    per = (v.groupby("gold")
             .agg(clip_recall=("clip_correct", "mean"),
                  serve_recall=("serve_correct", "mean"),
                  top3=("serve_top3_hit", "mean"),
                  n=("gold", "size"))
             .reset_index().sort_values("serve_recall", ascending=False))

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 7.6),
                                  gridspec_kw={"width_ratios": [1.45, 1]})
    long = per.melt(id_vars="gold", value_vars=["clip_recall", "serve_recall"],
                    var_name="path", value_name="recall")
    long["path"] = long.path.map({"clip_recall": "trimmed clip", "serve_recall": "deployed path"})
    sns.barplot(long, y="gold", x="recall", hue="path", ax=ax,
                palette=[BLUE, AMBER], edgecolor="none", orient="y")
    ax.set_title("R2 · Per-sign recall, both paths")
    ax.set_xlabel("recall"); ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=7.5)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_xlim(0, 1)

    # Does more training data explain a sign being easy? Largely not -- which
    # points at the sign's own phonology rather than at data volume.
    sns.regplot(per, x="n", y="serve_recall", ax=ax2, color=AMBER,
                scatter_kws={"s": 34, "alpha": .75, "edgecolor": "white"},
                line_kws={"color": RED, "lw": 1.6})
    r = per.n.corr(per["serve_recall"])
    ax2.set_title(f"R2b · Test support vs recall (r = {r:.2f})")
    ax2.set_xlabel("test clips for this sign"); ax2.set_ylabel("deployed recall")
    for _, row in per.nlargest(3, "serve_recall").iterrows():
        ax2.annotate(row.gold, (row.n, row.serve_recall), fontsize=7,
                     xytext=(3, 4), textcoords="offset points", color=MUTED)
    for _, row in per.nsmallest(3, "serve_recall").iterrows():
        ax2.annotate(row.gold, (row.n, row.serve_recall), fontsize=7,
                     xytext=(3, -9), textcoords="offset points", color=MUTED)
    save(fig, "r2_per_sign.png")
    return per


def r3_confusion(df):
    """Structure, not noise."""
    v = df[df.in_vocab & df.spoke]
    labels = sorted(set(v.gold) | set(v.serve_pred))
    mat = pd.crosstab(v.gold, v.serve_pred).reindex(index=labels, columns=labels, fill_value=0)
    norm = mat.div(mat.sum(axis=1).replace(0, 1), axis=0)

    fig, ax = plt.subplots(figsize=(11.5, 10))
    sns.heatmap(norm, ax=ax, cmap="rocket_r", vmin=0, vmax=1,
                square=True, linewidths=.3, linecolor="white",
                cbar_kws={"label": "fraction of spoken answers", "shrink": .55})
    ax.set_title("R3 · Confusion, deployed path (row-normalised)")
    ax.set_xlabel("what it said"); ax.set_ylabel("what was signed")
    ax.tick_params(labelsize=6.5)
    save(fig, "r3_confusion.png")

    # off-diagonal pairs, as a ranked list
    off = (mat.where(~np.eye(len(mat), dtype=bool))
              .stack().reset_index())
    off.columns = ["gold", "said", "n"]
    return off[off.n > 0].sort_values("n", ascending=False).head(15)


def r4_confidence(df):
    """Does confidence separate right from wrong, and where should the gate sit?"""
    d = df.copy()
    d["outcome"] = np.where(d.clip_correct, "correct",
                    np.where(d.gold == "unknown", "reject class", "wrong"))

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    sns.violinplot(d, x="outcome", y="clip_conf", ax=axes[0], cut=0,
                   order=["correct", "wrong", "reject class"],
                   hue="outcome", legend=False,
                   palette={"correct": GREEN, "wrong": RED, "reject class": GREY},
                   inner="quartile")
    axes[0].set_title("R4 · Confidence by outcome")
    axes[0].set_xlabel(""); axes[0].set_ylabel("confidence")

    v = d[d.in_vocab]
    v = v.assign(outcome=np.where(v.clip_correct, "correct", "wrong"))
    sns.ecdfplot(v, x="clip_conf", hue="outcome", ax=axes[1],
                 hue_order=["correct", "wrong"], palette=[GREEN, RED])
    axes[1].set_title("R4b · What a threshold discards")
    axes[1].set_xlabel("confidence"); axes[1].set_ylabel("fraction below")
    if axes[1].get_legend():
        axes[1].get_legend().set_title(None)

    # precision/recall/F1 as the gate moves
    ts = np.arange(0, .96, .02)
    rows = []
    for t in ts:
        spoke = (d.clip_conf >= t) & (d.clip_pred != "unknown")
        tp = int((spoke & d.clip_correct & d.in_vocab).sum())
        rec = tp / max(1, int(d.in_vocab.sum()))
        prec = tp / max(1, int(spoke.sum()))
        rows.append({"t": t, "recall": rec, "precision": prec,
                     "F1": 0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)})
    sweep = pd.DataFrame(rows).melt("t", var_name="metric", value_name="value")
    sns.lineplot(sweep, x="t", y="value", hue="metric", ax=axes[2],
                 palette={"recall": BLUE, "precision": GREEN, "F1": AMBER}, lw=1.9)
    best = pd.DataFrame(rows).loc[pd.DataFrame(rows).F1.idxmax()]
    axes[2].axvline(0.372, color=RED, ls="--", lw=1.2)
    axes[2].text(0.382, .05, "deployed\n0.372", color=RED, fontsize=7)
    axes[2].set_title(f"R4c · Gate sweep (best F1 {best.F1:.3f} at {best.t:.2f})")
    axes[2].set_xlabel("confidence threshold"); axes[2].set_ylabel("")
    axes[2].legend(frameon=False, fontsize=8)
    save(fig, "r4_confidence.png")
    return best


def r5_segmenter(df):
    """What the segmenter does to the clip."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    seg = df[df.segmented]
    sns.histplot(seg, x="seg_frames", bins=28, ax=axes[0], color=AMBER, edgecolor="white")
    axes[0].axvline(32, color=RED, ls="--", lw=1.2)
    axes[0].text(32.6, axes[0].get_ylim()[1] * .85, "model\nresamples to 32",
                 fontsize=7, color=RED)
    axes[0].set_title("R5 · Segment length")
    axes[0].set_xlabel("frames emitted")

    # does a badly-sized segment predict a miss?
    s = seg[seg.in_vocab].copy()
    s["bucket"] = pd.cut(s.seg_frames, [0, 12, 18, 24, 32, 100],
                         labels=["≤12", "13–18", "19–24", "25–32", ">32"])
    agg = s.groupby("bucket", observed=True).agg(
        recall=("serve_correct", "mean"), n=("gold", "size")).reset_index()
    sns.barplot(agg, x="bucket", y="recall", ax=axes[1], color=AMBER, edgecolor="none")
    for i, row in agg.iterrows():
        axes[1].text(i, row.recall + .012, f"n={row.n}", ha="center", fontsize=7, color=MUTED)
    axes[1].set_title("R5b · Short segments are where recall dies")
    axes[1].set_xlabel("frames in the segment"); axes[1].set_ylabel("deployed recall")

    sns.histplot(seg, x="close_lag_frames", bins=14, ax=axes[2], color=GREEN, edgecolor="white")
    axes[2].set_title("R5c · Stillness before the sign closes")
    axes[2].set_xlabel("frames of rest consumed")
    save(fig, "r5_segmenter.png")
    return agg


def r6_path_delta(df):
    """Where the deployed path loses, per sign."""
    v = df[df.in_vocab]
    per = (v.groupby("gold").agg(clip_recall=("clip_correct", "mean"),
                                 serve_recall=("serve_correct", "mean")).reset_index())
    per["delta"] = per["serve_recall"] - per["clip_recall"]
    per = per.sort_values("delta")

    fig, ax = plt.subplots(figsize=(7.6, 8.2))
    colors = [RED if d < 0 else GREEN for d in per.delta]
    ax.barh(per.gold, per.delta, color=colors, height=.72)
    ax.axvline(0, color=INK, lw=1)
    ax.set_title("R6 · Cost of the deployed path, per sign")
    ax.set_xlabel("deployed recall − trimmed-clip recall")
    ax.tick_params(axis="y", labelsize=7.5)
    ax.text(.02, .02, f"mean {per.delta.mean():+.3f}", transform=ax.transAxes,
            fontsize=8.5, color=MUTED)
    save(fig, "r6_path_delta.png")
    return per


def main() -> None:
    if not CSV.is_file():
        raise SystemExit(f"missing {CSV} — run: python src/dump_predictions.py")
    df = pd.read_csv(CSV).fillna({"serve_pred": "", "clip_pred": ""})
    print(f"loaded {len(df)} rows, {df.participant.nunique()} participants\n")

    per_part = r1_participants(df)
    per_sign = r2_per_sign(df)
    pairs = r3_confusion(df)
    best = r4_confidence(df)
    buckets = r5_segmenter(df)
    delta = r6_path_delta(df)

    print("\n--- headline cuts ---")
    print(f"  per-signer deployed recall: {per_part.serve_recall.min():.3f}–{per_part.serve_recall.max():.3f} "
          f"(σ={per_part.serve_recall.std():.3f})")
    print(f"  best sign {per_sign.iloc[0].gold} {per_sign.iloc[0].serve_recall:.3f} | "
          f"worst {per_sign.iloc[-1].gold} {per_sign.iloc[-1].serve_recall:.3f}")
    print(f"  support↔recall correlation r = {per_sign.n.corr(per_sign["serve_recall"]):.3f}")
    print(f"  best-F1 threshold {best.t:.2f} (deployed 0.372)")
    print(f"  mean per-sign cost of the deployed path {delta.delta.mean():+.3f}")
    print("\n  top confusions:")
    for _, r in pairs.head(6).iterrows():
        print(f"    {r.gold:>12} -> {r.said:<12} {int(r.n)}")


if __name__ == "__main__":
    main()
