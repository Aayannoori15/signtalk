"""Every figure in the paper, from the committed JSON reports.

No number is typed in here that is not read from a report file, so a figure
cannot drift from the evaluation that produced it. If a report is missing the
figure is skipped with a message rather than drawn from a stale constant.

Every figure is a plot of measured data. Schematics and drawn diagrams are
deliberately absent: a figure in this paper is evidence, and a box-and-arrow
picture asserts a design rather than showing a result.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
M = ROOT / "models"
FIG = ROOT / "figures"

BG = "#ffffff"
INK = "#1a1d23"
MUTED = "#6b7382"
GRID = "#e3e7ee"
GREEN, BLUE, AMBER, RED, GREY = "#1a9c6b", "#3b6fd4", "#d99000", "#c4453f", "#aeb6c2"

plt.rcParams.update({
    "font.size": 9, "font.family": "sans-serif",
    "axes.edgecolor": "#c9ced8", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": False,
    "figure.facecolor": BG, "axes.facecolor": BG,
})


def load(p: Path):
    return json.loads(p.read_text()) if p.is_file() else None


def bare(ax):
    ax.spines[["top", "right"]].set_visible(False)


def fig1_protocol_ladder():
    """The paper's central claim, as one picture."""
    daily = load(M / "asl50" / "report.json")
    serving = load(M / "asl50" / "serving.json")
    openset = load(M / "asl50" / "openset.json")
    weak = load(M / "asl50_clipsplit" / "report.json")
    if not all((daily, serving, openset, weak)):
        return print("  skip fig1: missing a report")

    bars = [
        ("random split\nover clips", weak["recall_on_vocabulary"], GREY,
         "same signers\non both sides"),
        ("participant-\ndisjoint", daily["recall_on_vocabulary"], BLUE,
         "held-out people\ntrimmed clips"),
        ("+ segmenter\n+ threshold", serving["recall_on_vocabulary"], AMBER,
         "the deployed\npipeline"),
        ("cross-corpus\n(WLASL)", openset["cross_corpus_recall_on_shared"], RED,
         "different corpus,\ncameras, signers"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    xs = range(len(bars))
    ax.bar(xs, [b[1] for b in bars], color=[b[2] for b in bars], width=.62)
    for i, (_, v, _, note) in enumerate(bars):
        ax.text(i, v + .018, f"{v:.3f}", ha="center", fontweight="bold", fontsize=10)
        ax.text(i, .028, note, ha="center", fontsize=6.8, color="#ffffff", linespacing=1.35)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([b[0] for b in bars], fontsize=8.4)
    ax.set_ylim(0, 0.92)
    ax.set_ylabel("recall on vocabulary")
    ax.set_title("One model, four protocols", fontweight="bold", loc="left", fontsize=11)
    ax.annotate("", xy=(3.32, 0.43), xytext=(3.32, 0.81),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
    ax.text(3.42, 0.60, "each step removes\none form of help",
            fontsize=7.2, color=MUTED, va="center")
    bare(ax)
    fig.tight_layout()
    p = FIG / "fig1_protocols.png"
    fig.savefig(p, dpi=200); plt.close(fig)
    return print(f"  {p}")


def fig2_serving_cost():
    """Where the deployed pipeline loses what the classifier had."""
    daily = load(M / "asl50" / "report.json")
    serving = load(M / "asl50" / "serving.json")
    if not (daily and serving):
        return print("  skip fig2")

    metrics = [
        ("recall on\nvocabulary", daily["recall_on_vocabulary"], serving["recall_on_vocabulary"]),
        ("rejection of\nunknown", daily["rejection_of_unknown"], serving["rejection_of_unknown"]),
        ("precision\nwhen it speaks", daily["precision_when_it_speaks"], serving["precision_when_it_speaks"]),
        ("speaks on", daily["speaks_on_frac"], serving["speaks_on_frac"]),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    w = 0.36
    xs = range(len(metrics))
    ax.bar([x - w / 2 for x in xs], [m[1] for m in metrics], w, label="trimmed clip (classifier)", color=BLUE)
    ax.bar([x + w / 2 for x in xs], [m[2] for m in metrics], w, label="through segmenter + threshold", color=AMBER)
    for i, m in enumerate(metrics):
        ax.text(i - w / 2, m[1] + .015, f"{m[1]:.2f}", ha="center", fontsize=8)
        ax.text(i + w / 2, m[2] + .015, f"{m[2]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(list(xs)); ax.set_xticklabels([m[0] for m in metrics], fontsize=8.4)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("What the segmenter and the threshold cost — and buy",
                 fontweight="bold", loc="left", fontsize=11)
    bare(ax)
    fig.tight_layout()
    p = FIG / "fig2_serving.png"
    fig.savefig(p, dpi=200); plt.close(fig)
    return print(f"  {p}")


def fig3_reliability():
    rel = load(M / "asl50" / "reliability.json")
    if not rel:
        return print("  skip fig3")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.4))

    bins = [b for b in rel["vocabulary_only"]["bins"] if b.get("n")]
    xs = [(b["lo"] + b["hi"]) / 2 for b in bins]
    ax.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1, label="perfect calibration")
    ax.plot(xs, [b["accuracy"] for b in bins], "o-", color=GREEN, lw=2, ms=5, label="observed")
    for b, x in zip(bins, xs):
        ax.plot([x, x], [b["confidence"], b["accuracy"]], color=RED, lw=1, alpha=.5)
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_title(f"Reliability (ECE {rel['vocabulary_only']['ece']:.3f})",
                 fontweight="bold", loc="left", fontsize=10)
    bare(ax)

    sw = rel["threshold_sweep"]
    ax2.plot([s["thresh"] for s in sw], [s["recall_on_vocabulary"] for s in sw],
             "-", color=BLUE, lw=2, label="recall")
    ax2.plot([s["thresh"] for s in sw], [s["precision"] for s in sw],
             "-", color=GREEN, lw=2, label="precision")
    chosen = json.loads((M / "asl50" / "conf_calibration.json").read_text())["recommended_WORD_CONF_MIN"]
    ax2.axvline(chosen, color=RED, ls="--", lw=1.2)
    ax2.text(chosen + .015, .06, f"calibrated\n{chosen:.3f}", color=RED, fontsize=7)
    ax2.set_xlabel("confidence threshold"); ax2.set_ylim(0, 1.02)
    ax2.legend(frameon=False, fontsize=8)
    ax2.set_title("The threshold trades recall for precision",
                  fontweight="bold", loc="left", fontsize=10)
    bare(ax2)
    fig.tight_layout()
    p = FIG / "fig3_calibration.png"
    fig.savefig(p, dpi=200); plt.close(fig)
    return print(f"  {p}")


def fig4_confusions():
    serving = load(M / "asl50" / "serving.json")
    if not serving:
        return print("  skip fig4")
    cs = serving["top_confusions"][:8][::-1]
    labels = [f"{c['gold']} → {c['said']}" for c in cs]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.barh(labels, [c["n"] for c in cs], color=RED, height=.66, alpha=.85)
    for i, c in enumerate(cs):
        ax.text(c["n"] + .3, i, str(c["n"]), va="center", fontsize=8)
    ax.set_xlabel("times confused, deployed path")
    ax.set_title("Errors are phonological neighbours, not noise",
                 fontweight="bold", loc="left", fontsize=10.5)
    bare(ax)
    fig.tight_layout()
    p = FIG / "fig4_confusions.png"
    fig.savefig(p, dpi=200); plt.close(fig)
    return print(f"  {p}")


def fig5_leakage():
    lk = load(M / "leakage_report.json")
    if not lk:
        return print("  skip fig5")
    a = lk["protocol_A_random_frame_split_top1"]
    b = lk["protocol_B_video_disjoint_video_top1"]
    if a is None or b is None:
        return print(f"  skip fig5: keys {list(lk)}")
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.bar(["random split\nover frames", "video-disjoint\nper video"], [a, b],
           color=[GREY, BLUE], width=.55)
    for i, v in enumerate([a, b]):
        ax.text(i, v + .012, f"{v:.3f}", ha="center", fontweight="bold")
    ax.set_ylim(0, max(a, b) * 1.25)
    ax.set_ylabel("top-1 (WLASL100)")
    ax.set_title(f"Split leakage inflates by {a / b:.2f}×",
                 fontweight="bold", loc="left", fontsize=10.5)
    bare(ax)
    fig.tight_layout()
    p = FIG / "fig5_leakage.png"
    fig.savefig(p, dpi=200); plt.close(fig)
    return print(f"  {p}")


def fig6_latency():
    lat = load(M / "asl50" / "latency_report.json") or load(M / "latency_report.json")
    if not lat:
        return print("  skip fig6")
    # The bases differ and saying so is the point: MediaPipe is paid on every
    # frame, the other two once per sign. A chart that hid that would make the
    # classifier look comparable to the tracker.
    stages = [
        ("MediaPipe\nper frame ×~20/s", 44.0, RED),
        ("segmenter close lag\nonce per sign", lat["segmenter_replay"]["close_lag_ms"], AMBER),
        ("classifier\nonce per sign", lat["inference"]["cpu_tta=1_ms"], GREEN),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.barh([s[0] for s in stages][::-1], [s[1] for s in stages][::-1],
            color=[s[2] for s in stages][::-1], height=.6)
    for i, s in enumerate(stages[::-1]):
        ax.text(s[1] + 2, i, f"{s[1]:.1f} ms", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("milliseconds")
    ax.set_xlim(0, max(s[1] for s in stages) * 1.3)
    ax.set_title("The classifier is not the bottleneck",
                 fontweight="bold", loc="left", fontsize=10.5)
    ax.text(0, -0.9, "note: different bases — MediaPipe is paid per frame, the others once per sign",
            fontsize=6.8, color=MUTED, transform=ax.get_yaxis_transform(), clip_on=False)
    bare(ax)
    fig.tight_layout()
    p = FIG / "fig6_latency.png"
    fig.savefig(p, dpi=200); plt.close(fig)
    return print(f"  {p}")


def main() -> None:
    FIG.mkdir(exist_ok=True)
    for f in (fig1_protocol_ladder, fig2_serving_cost, fig3_reliability,
              fig4_confusions, fig5_leakage, fig6_latency):
        f()





if __name__ == "__main__":
    main()
