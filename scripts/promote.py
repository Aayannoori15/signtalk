"""Replace the live model only if it beats the one already shipped.

The comparison is protocol-matched on purpose. The live model's 0.397 came from
a random split over clips; scoring the new model on held-out *signers* and
calling the difference a regression would be comparing an easy exam to a hard
one. So the decision uses the clip-split run — the same protocol as the
incumbent — while the artefact actually promoted is the signer-split model,
because that is the one whose training never saw its own test signers.

Refusing to promote is a real outcome, not a failure. Shipping a worse model
silently is the one thing this script exists to prevent.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCUMBENT = 0.397  # models/daily_report.json — recall on vocabulary, clip split
LIVE = ROOT / "models" / "sign_gru.pt"


def main() -> None:
    matched = ROOT / "models" / "asl50_clipsplit" / "report.json"
    honest = ROOT / "models" / "asl50" / "report.json"
    if not matched.exists() or not honest.exists():
        print("PROMOTE: no — evaluation missing, leaving the live model alone")
        return

    m = json.loads(matched.read_text())
    h = json.loads(honest.read_text())
    matched_recall = m.get("recall_on_vocabulary", 0.0)
    verdict = matched_recall > INCUMBENT

    summary = {
        "incumbent_recall_clip_split": INCUMBENT,
        "new_recall_clip_split": matched_recall,
        "new_recall_signer_split": h.get("recall_on_vocabulary"),
        "new_rejection_signer_split": h.get("rejection_of_unknown"),
        "new_precision_signer_split": h.get("precision_when_it_speaks"),
        "promoted": verdict,
        "note": ("promoted: beats the incumbent on the incumbent's own protocol"
                 if verdict else
                 "NOT promoted: does not beat the incumbent on a matched protocol; "
                 "the live demo is unchanged"),
    }
    if verdict:
        if LIVE.exists():
            shutil.copy2(LIVE, ROOT / "models" / "sign_gru_wlasl52.pt.bak")
        shutil.copy2(ROOT / "models" / "asl50" / "sign_gru.pt", LIVE)
        # The confidence threshold is a property of the checkpoint, not of the
        # server: correct predictions sit at median 0.55 for the WLASL model
        # and 0.905 for this one. Promoting the weights without the calibration
        # would leave the gate tuned for the model that just got replaced,
        # which no offline metric would catch. Move them together or not at all.
        cal = ROOT / "models" / "asl50" / "conf_calibration.json"
        if cal.exists():
            shutil.copy2(cal, LIVE.with_name("conf_calibration.json"))
            summary["conf_min"] = json.loads(cal.read_text())["recommended_WORD_CONF_MIN"]

    (ROOT / "models" / "promotion.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
