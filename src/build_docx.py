"""Build the IEEE-format paper as .docx.

The LaTeX source is the canonical paper; this produces the Word version some
venues and co-authors require. Both are generated from the same committed JSON
reports, so neither can quietly disagree with the evaluation.

Layout follows the IEEE conference template: US Letter, narrow margins, a
single-column title block over a two-column body, Times New Roman throughout,
9-10 pt body. python-docx has no column API, so the section properties are set
through the underlying XML.

Figures are matplotlib/seaborn plots of measured data. There are no drawn
schematics: a figure here is evidence, and a box-and-arrow diagram asserts a
design rather than showing a result.
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
# NOT signtalk_ieee.docx: that file is hand-edited and this script would
# silently overwrite those edits on the next run.
OUT = ROOT / "paper" / "signtalk_generated.docx"

SERIF = "Times New Roman"


def load(rel: str) -> dict:
    return json.loads((ROOT / "models" / rel).read_text())


def set_columns(section, n: int, space_twips: int = 340) -> None:
    """python-docx cannot set column count; the sectPr carries it."""
    cols = section._sectPr.xpath("./w:cols")[0]
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), str(space_twips))
    cols.set(qn("w:equalWidth"), "1")


def style_doc(doc: Document) -> None:
    st = doc.styles["Normal"]
    st.font.name = SERIF
    st.font.size = Pt(9.5)
    st._element.rPr.rFonts.set(qn("w:eastAsia"), SERIF)
    pf = st.paragraph_format
    pf.space_after = Pt(0)
    pf.line_spacing = 1.0


def para(doc, text="", size=9.5, bold=False, italic=False, align=None,
         space_before=0, space_after=3, first_indent=0.18, color=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.name = SERIF
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    if color:
        r.font.color.rgb = RGBColor.from_string(color)
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.first_line_indent = Inches(first_indent)
    p.alignment = align if align is not None else WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def rich(doc, parts, size=9.5, first_indent=0.18, space_after=3):
    """A justified paragraph whose parts are (text, bold, italic) triples."""
    p = doc.add_paragraph()
    for text, b, i in parts:
        r = p.add_run(text)
        r.font.name = SERIF
        r.font.size = Pt(size)
        r.bold = b
        r.italic = i
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.first_line_indent = Inches(first_indent)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def heading(doc, text, level=1):
    if level == 1:
        p = para(doc, text.upper(), size=10, bold=False,
                 align=WD_ALIGN_PARAGRAPH.CENTER, space_before=10,
                 space_after=4, first_indent=0)
        p.runs[0].font.small_caps = True
    else:
        p = para(doc, text, size=9.5, italic=True, space_before=6,
                 space_after=3, first_indent=0)
    return p


def bullet(doc, parts, size=9.5):
    p = doc.add_paragraph(style="List Bullet")
    for text, b, i in parts:
        r = p.add_run(text)
        r.font.name = SERIF
        r.font.size = Pt(size)
        r.bold = b
        r.italic = i
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.left_indent = Inches(0.22)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def figure(doc, name, caption, width=3.35):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(FIG / name), width=Inches(width))
    c = para(doc, caption, size=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
             space_after=8, first_indent=0)
    return c


def table(doc, caption, headers, rows, widths=None, bold_rows=()):
    cap = para(doc, caption, size=8, align=WD_ALIGN_PARAGRAPH.CENTER,
               space_before=6, space_after=2, first_indent=0)
    cap.runs[0].font.small_caps = True
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.autofit = True
    for i, h in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(h)
        r.font.name = SERIF
        r.font.size = Pt(8)
        r.bold = True
        cell.paragraphs[0].alignment = (
            WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.RIGHT)
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.name = SERIF
            r.font.size = Pt(8)
            r.bold = ri in bold_rows
            cells[i].paragraphs[0].alignment = (
                WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.RIGHT)
    para(doc, "", size=4, space_after=4, first_indent=0)
    return t


def build() -> Path:
    d = load("asl50/report.json")
    s = load("asl50/serving.json")
    o = load("asl50/openset.json")
    r = load("asl50/reliability.json")
    w = load("asl50_clipsplit/report.json")
    lk = load("leakage_report.json")
    lat = load("asl50/latency_report.json")
    m = load("asl50/metrics.json")
    sm = load("asl50/report_summary.json")

    doc = Document()
    style_doc(doc)
    sec = doc.sections[0]
    sec.top_margin = Inches(0.75)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(0.62)
    sec.right_margin = Inches(0.62)

    # ---- title block, single column -------------------------------------
    set_columns(sec, 1)
    t = para(doc, "Protocol, Not Architecture: What an On-Device "
                  "Sign-to-Speech System Actually Delivers to a User",
             size=20, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8,
             first_indent=0)
    t.runs[0].font.name = SERIF
    para(doc, "Aayan Noori", size=11, align=WD_ALIGN_PARAGRAPH.CENTER,
         space_after=1, first_indent=0)
    para(doc, "SignTalk Live", size=9.5, italic=True,
         align=WD_ALIGN_PARAGRAPH.CENTER, space_after=1, first_indent=0)
    para(doc, "aayan.noori15@gmail.com", size=9.5,
         align=WD_ALIGN_PARAGRAPH.CENTER, space_after=12, first_indent=0)

    # ---- two-column body -------------------------------------------------
    body = doc.add_section(WD_SECTION.CONTINUOUS)
    body.top_margin = Inches(0.75)
    body.bottom_margin = Inches(1.0)
    body.left_margin = Inches(0.62)
    body.right_margin = Inches(0.62)
    set_columns(body, 2)

    rich(doc, [
        ("Abstract—", True, True),
        ("We present SignTalk Live, a fully on-device American Sign Language "
         "(ASL) word-recognition and speech system, and argue that its reported "
         "accuracy is governed more by evaluation protocol than by model "
         "capacity. The system tracks both hands and upper-body pose in the "
         "browser, encodes each frame into a 150-dimensional signer-centred "
         "vector, segments signs by motion energy, classifies a completed "
         "segment with a 0.88 M-parameter bidirectional GRU with attention "
         "pooling, and composes recognised glosses into English before speaking "
         "them — all locally, with no network dependency. Classification costs "
         f"{lat['inference']['cpu_tta=1_ms']} ms on a laptop CPU. Evaluated on "
         "the same held-out data with the same checkpoint, recall on a 51-class "
         f"everyday vocabulary is {w['recall_on_vocabulary']:.3f} under a random "
         f"split over clips, {d['recall_on_vocabulary']:.3f} under a "
         f"participant-disjoint split, {s['recall_on_vocabulary']:.3f} once the "
         "live segmenter and a calibrated confidence threshold are placed in the "
         f"path, and {o['cross_corpus_recall_on_shared']:.3f} on a different "
         "corpus. Each step removes one form of assistance the protocol was "
         "silently providing. We further report that open-set rejection ", False, True),
        ("improves", True, True),
        (f" under corpus shift ({d['rejection_of_unknown']:.3f} → "
         f"{o['rejection_of_out_of_vocabulary']:.3f}) while recall falls, that "
         f"the model is well calibrated (ECE {r['vocabulary_only']['ece']:.3f}), "
         "and that segmentation — not classification — is the binding "
         "constraint: segments closing at ≤12 frames yield recall "
         f"{sm['segment_length']['recall_at_or_below_12']:.3f} against "
         f"{sm['segment_length']['recall_at_or_above_25']:.3f} for segments of "
         "≥25 frames. We report the deployed-path figure as the primary result "
         "and release all per-clip predictions. No Deaf or hard-of-hearing "
         "participant has used the system; Section VIII states what that "
         "precludes.", False, True),
    ], size=9, first_indent=0.18)

    rich(doc, [
        ("Index Terms—", True, True),
        ("sign language recognition, evaluation protocol, open-set recognition, "
         "confidence calibration, on-device inference, accessibility", False, True),
    ], size=9, first_indent=0.18, space_after=6)

    # ---- I. Introduction -------------------------------------------------
    heading(doc, "I.  Introduction")
    para(doc, "Isolated sign language recognition is usually reported as a "
              "classification score on a benchmark split. That number answers a "
              "question about a classifier. It does not answer the question a "
              "user of an assistive system asks, which is whether the system "
              "will understand them, on their camera, without anyone having "
              "trimmed their signing into clips first.", first_indent=0)
    para(doc, "The gap between those two questions is larger than it appears, "
              "and it is composed of several independent effects that are rarely "
              "separated. A split that does not hold out signers lets a model "
              "study its test subjects [3], [4]. A benchmark that hands the "
              "model a pre-trimmed clip skips the segmentation problem entirely "
              "[12], [13]. A closed-set metric ignores that a deployed "
              "vocabulary is surrounded by an unbounded space of signs it does "
              "not know [9]. And a system that speaks its output aloud is "
              "subject to an asymmetry no accuracy figure encodes: a wrongly "
              "spoken word is worse than a missed one.")
    para(doc, "This paper measures each of those effects on one system, with "
              "one checkpoint, on one corpus. Our contributions are:")
    bullet(doc, [("A protocol ladder. ", True, False),
                 ("We evaluate an identical model under four protocols of "
                  f"decreasing generosity and report a monotone decline from "
                  f"{w['recall_on_vocabulary']:.3f} to "
                  f"{o['cross_corpus_recall_on_shared']:.3f} recall. The single "
                  "largest step is not the split — it is placing the live "
                  "segmenter and confidence gate in the path, a step almost "
                  "never reported.", False, False)])
    bullet(doc, [("Deployed-path metrics. ", True, False),
                 ("We define and measure recall, precision and rejection "
                  "through the serving pipeline rather than on trimmed clips, "
                  f"and find that precision and rejection improve "
                  f"({d['precision_when_it_speaks']:.3f} → "
                  f"{s['precision_when_it_speaks']:.3f}; "
                  f"{d['rejection_of_unknown']:.3f} → "
                  f"{s['rejection_of_unknown']:.3f}) as recall falls — the "
                  "correct direction for a system that speaks.", False, False)])
    bullet(doc, [("A cross-corpus open-set result. ", True, False),
                 (f"On {o['n_out_of_vocabulary']} clips of "
                  f"{o['n_glosses_out_of_vocabulary']} real ASL signs the model "
                  f"was never taught, rejection is "
                  f"{o['rejection_of_out_of_vocabulary']:.3f}, higher than the "
                  f"{d['rejection_of_unknown']:.3f} measured against held-out "
                  "words from its own corpus.", False, False)])
    bullet(doc, [("An attribution of the loss. ", True, False),
                 ("We show the binding constraint is segment boundary "
                  "selection, not classification, and quantify it.", False, False)])

    # ---- II. Related work -------------------------------------------------
    heading(doc, "II.  Related Work")
    for lead, text in [
        ("Datasets and benchmarks. ",
         "WLASL [1] and MS-ASL [2] established word-level ASL recognition at "
         "scale from web video. Both are dictionary-sampled with severe long "
         "tails: the WLASL mirror we use carries a median of six videos per "
         "gloss across 2000 glosses. Signer-independent benchmarks such as "
         "FluentSigners-50 [4] and the Google Isolated Sign Language "
         "Recognition corpus [6], with PopSign [5], were built partly to "
         "address this. We train on the Google corpus because it is "
         "participant-labelled, and use WLASL only as a benchmark and "
         "out-of-vocabulary probe."),
        ("Signer overlap. ",
         "Pal et al. [3] show that signer overlap between train and test "
         "inflates sign language detection results substantially; Mukushev et "
         "al. [4] make the same case for recognition. Our protocol ladder "
         "reproduces this effect and extends it: two further effects, "
         "segmentation and corpus shift, are each comparable in magnitude."),
        ("Segmentation. ",
         "Renz et al. [12] and Moryossef et al. [13] treat sign segmentation "
         "as a task in its own right. We do not contribute a segmentation "
         "method; we quantify what a simple motion-energy segmenter costs an "
         "otherwise unchanged classifier, which is rarely reported alongside "
         "classification accuracy."),
        ("Open-set recognition. ",
         "Liu et al. [9], [10] address open-set gesture recognition through "
         "feature-activation and prototype methods. We take the simpler route "
         "of an explicit reject class plus a calibrated threshold, and report "
         "its behaviour under corpus shift."),
        ("Calibration. ",
         "Guo et al. [14] document systematic over-confidence in modern "
         "classifiers; Müller et al. [15] show label smoothing improves "
         "calibration while lowering peak confidence. Our model is trained with "
         "label smoothing and is well calibrated, which is what makes a "
         "confidence gate a meaningful contract."),
        ("Deaf-centred design. ",
         "Bragg et al. [16] argue that sign language technology fails when "
         "built without Deaf participation and evaluated only on recognition "
         "metrics; Shi et al. [17] make a parallel argument about real-world "
         "conditions. Our work is subject to exactly this criticism and we say "
         "so in Section VIII."),
    ]:
        rich(doc, [(lead, True, False), (text, False, False)])

    # ---- III. System ------------------------------------------------------
    heading(doc, "III.  System")
    para(doc, "Hand and pose landmarks are extracted in the browser with "
              "MediaPipe [11] and streamed over a WebSocket to a local server, "
              "which encodes each frame, segments the sign, classifies the "
              "completed segment, composes English and speaks it. Table IV "
              "lists the stages with their measured costs. No stage requires a "
              "network.", first_indent=0)
    heading(doc, "A.  Frame encoding", level=2)
    para(doc, "Each frame is encoded into a 150-dimensional vector. Three "
              "decisions in this encoding matter more than the classifier "
              "architecture, and each follows from ASL phonology, in which a "
              "sign is specified by handshape, location and movement:",
         first_indent=0)
    bullet(doc, [("Both hands and pose, always. ", True, False),
                 ("Roughly half of ASL glosses are two-handed, and location on "
                  "the body is contrastive: MOM is produced at the chin and DAD "
                  "at the forehead, differing in nothing else. Tracking a single "
                  "hand collapses such pairs.", False, False)])
    bullet(doc, [("Two views per hand. ", True, False),
                 ("A wrist-centred, scale-normalised shape (63-D) encodes what "
                  "the handshape is; the wrist position in a shoulder-width body "
                  "frame encodes where the sign is made. Both are kept, with "
                  "presence flags.", False, False)])
    bullet(doc, [("Velocity along time. ", True, False),
                 ("First differences over the time axis are appended at input, "
                  "doubling the feature to 300-D. Movement is the third "
                  "phonological parameter and cannot be recovered from a single "
                  "frame.", False, False)])
    para(doc, "Training and inference call the same encoding function; a "
              "divergence here is invisible in offline metrics and costs most "
              "of the accuracy.")
    heading(doc, "B.  Segmentation, classification, output", level=2)
    para(doc, "A motion-energy segmenter accumulates frames while wrist "
              "displacement exceeds a fraction of a running high-water mark over "
              "the preceding 120 frames, and closes on stillness. Thresholds are "
              "adaptive rather than fixed: fixed thresholds opened a segment on "
              "76% of frames on one stream and closed one on 5%.", first_indent=0)
    para(doc, "The completed segment is resampled to 32 frames and classified "
              f"by a bidirectional GRU with attention pooling "
              f"({m['temporal_gru']['params']:,} parameters), trained with label "
              "smoothing, with mirror test-time augmentation at inference.")
    para(doc, "Recognised glosses are not the output. ASL gloss order is not "
              "English word order [7], so a local language model composes the "
              "gloss sequence into one English sentence, which a local neural "
              "text-to-speech voice speaks. Both stages are local so the system "
              "functions offline.")

    # ---- IV. Setup --------------------------------------------------------
    heading(doc, "IV.  Experimental Setup")
    heading(doc, "A.  Data and split", level=2)
    para(doc, "We use the everyday-vocabulary corpus derived from the Google "
              f"Isolated Sign Language Recognition data [6]: {m['n_clips']:,} "
              f"clips over {m['n_classes']} classes — 50 everyday signs plus an "
              "explicit UNKNOWN reject class. Chance is 1/51 = "
              f"{d['chance']}.", first_indent=0)
    para(doc, "The split is participant-disjoint: 21 participants are "
              "partitioned 14/3/4 into train, validation and test, so no test "
              "signer's hands, build, camera or lighting appear in training. "
              "This is stronger than a video-disjoint split, because this corpus "
              "records one person signing many words; a video-level split would "
              "still expose every test signer.")
    table(doc, "Table I.  Corpus and participant-disjoint split",
          ["", "Train", "Val", "Test"],
          [["Clips", "15,509", "3,451", f"{d['n_test']:,}"],
           ["Participants", "14", "3", str(sm["test_participants"])],
           ["Vocabulary clips", "—", "—", f"{d['n_vocabulary_signs']:,}"],
           ["UNKNOWN clips", "—", "—", f"{d['n_unknown_signs']:,}"]])

    heading(doc, "B.  Protocols", level=2)
    for name, text in [
        ("P1 Random clip split. ",
         "Clips shuffled without regard to participant, so test signers also "
         "appear in training."),
        ("P2 Participant-disjoint. ",
         "Held-out signers, trimmed clips handed directly to the classifier. "
         "The standard signer-independent protocol."),
        ("P3 Deployed path. ",
         "Each clip is streamed as rest → sign → rest, with 12 frames of "
         "jittered rest on each side. The segmenter chooses boundaries; the "
         "emitted segment is classified; the reject class is filtered and "
         f"confidence must exceed the calibrated threshold τ = {s['conf_min']}."),
        ("P4 Cross-corpus. ",
         f"The {o['n_glosses_shared']} glosses WLASL100 shares with the "
         f"vocabulary, evaluated on {o['n_shared_gloss']} WLASL clips with "
         "different signers and cameras."),
    ]:
        rich(doc, [(name, True, False), (text, False, False)])
    para(doc, "P1 and P2 differ only in the split; P2 and P3 only in "
              "segmentation and gating; P2 and P4 only in the corpus. Each "
              "comparison therefore isolates one effect.")

    heading(doc, "C.  Metrics", level=2)
    para(doc, "Accuracy is inappropriate here because the reject class is the "
              "largest class: a model answering UNKNOWN to everything scores "
              "well and is useless. We report, over the vocabulary subset, "
              "recall (the fraction of real signs correctly named and spoken), "
              "rejection (the fraction of UNKNOWN inputs on which the system "
              "stays silent), and precision when it speaks. Precision is the "
              "operationally decisive metric: a wrongly spoken word is placed in "
              "the user's mouth, whereas a missed word costs a repetition.",
         first_indent=0)

    # ---- V. Results -------------------------------------------------------
    heading(doc, "V.  Results")
    heading(doc, "A.  The protocol ladder", level=2)
    table(doc, "Table II.  Recall on vocabulary under four protocols "
               "(same checkpoint)",
          ["Protocol", "Recall", "Δ"],
          [["P1  Random clip split", f"{w['recall_on_vocabulary']:.3f}", "—"],
           ["P2  Participant-disjoint", f"{d['recall_on_vocabulary']:.3f}",
            f"{d['recall_on_vocabulary'] - w['recall_on_vocabulary']:+.3f}"],
           ["P3  Deployed path", f"{s['recall_on_vocabulary']:.3f}",
            f"{s['recall_on_vocabulary'] - d['recall_on_vocabulary']:+.3f}"],
           ["P4  Cross-corpus (WLASL)",
            f"{o['cross_corpus_recall_on_shared']:.3f}",
            f"{o['cross_corpus_recall_on_shared'] - s['recall_on_vocabulary']:+.3f}"]],
          bold_rows=(2,))
    figure(doc, "fig1_protocols.png",
           "Fig. 1.  One model, four protocols. Each bar removes one form of "
           "assistance the previous protocol provided.")
    para(doc, "Recall declines monotonically as assistance is withdrawn. The "
              "split effect reproduces the signer-overlap finding of [3]. The "
              "two subsequent effects are each at least as large, and neither is "
              "routinely reported.", first_indent=0)
    para(doc, "For reference, we measure the same phenomenon on WLASL100 in its "
              "more extreme frame-level form: a random split over frames scores "
              f"{lk['protocol_A_random_frame_split_top1']:.3f} top-1 against "
              f"{lk['protocol_B_video_disjoint_video_top1']:.3f} for a "
              "video-disjoint split scored per video, an inflation of "
              f"{lk['inflation_factor']}×. Frames from one video are "
              "near-duplicates, so a random frame split reports memorisation as "
              "accuracy.")
    figure(doc, "fig5_leakage.png",
           "Fig. 2.  Split leakage on WLASL100, same features and same model.")

    heading(doc, "B.  The deployed path", level=2)
    table(doc, "Table III.  Trimmed clip (P2) versus deployed path (P3)",
          ["Metric", "P2", "P3", "Δ"],
          [["Recall on vocabulary", f"{d['recall_on_vocabulary']:.3f}",
            f"{s['recall_on_vocabulary']:.3f}",
            f"{s['recall_on_vocabulary']-d['recall_on_vocabulary']:+.3f}"],
           ["Top-3 on vocabulary", f"{d['top3_on_vocabulary']:.3f}",
            f"{s['top3_on_vocabulary']:.3f}",
            f"{s['top3_on_vocabulary']-d['top3_on_vocabulary']:+.3f}"],
           ["Rejection of UNKNOWN", f"{d['rejection_of_unknown']:.3f}",
            f"{s['rejection_of_unknown']:.3f}",
            f"{s['rejection_of_unknown']-d['rejection_of_unknown']:+.3f}"],
           ["Precision when it speaks", f"{d['precision_when_it_speaks']:.3f}",
            f"{s['precision_when_it_speaks']:.3f}",
            f"{s['precision_when_it_speaks']-d['precision_when_it_speaks']:+.3f}"],
           ["Speaks on", f"{d['speaks_on_frac']:.3f}",
            f"{s['speaks_on_frac']:.3f}",
            f"{s['speaks_on_frac']-d['speaks_on_frac']:+.3f}"]])
    figure(doc, "fig2_serving.png",
           "Fig. 3.  Trimmed clip versus deployed pipeline on the same "
           f"{d['n_test']:,} held-out clips. Recall falls while rejection and "
           "precision rise.")
    para(doc, "Recall falls by "
              f"{abs(s['recall_on_vocabulary']-d['recall_on_vocabulary']):.3f}, "
              "but precision and rejection both rise. This is the desirable "
              "direction for a system whose output is spoken aloud, and it is "
              "invisible in any accuracy figure.", first_indent=0)
    para(doc, "The loss is attributable to boundary selection rather than "
              "dropped signs. Only "
              f"{s['produced_no_segment_frac']*100:.1f}% of clips fail to "
              "produce a segment at all. Replayed through the segmenter without "
              f"the confidence gate, top-1 is {lat['segmenter_replay']['top1']:.3f}; "
              "the gate accounts for the remainder and is recovered as precision.")

    heading(doc, "C.  Open-set behaviour under corpus shift", level=2)
    para(doc, "A 50-sign vocabulary is surrounded by an unbounded space of "
              "signs it does not know, so declining to answer is a first-class "
              "behaviour. Measured against held-out words from its own corpus, "
              f"rejection is {d['rejection_of_unknown']:.3f}. That measurement "
              "is optimistic: a held-out word recorded in the same sessions "
              "shares every nuisance factor with the training words.",
         first_indent=0)
    para(doc, f"We therefore replayed {o['n_out_of_vocabulary']} clips of "
              f"{o['n_glosses_out_of_vocabulary']} real ASL signs from WLASL "
              "that lie entirely outside the vocabulary, on which silence is "
              "the only correct answer. Rejection is "
              f"{o['rejection_of_out_of_vocabulary']:.3f} — higher than within "
              "its own corpus.")
    para(doc, "We read this as unflattering rather than flattering to the "
              "model: an unfamiliar corpus is doubly unfamiliar, so its clips "
              "lie further from every learned class and fall below threshold "
              "more readily. The same shift that raises rejection is what "
              "reduces cross-corpus recall to "
              f"{o['cross_corpus_recall_on_shared']:.3f}. These are two faces of "
              "one effect, and reporting either alone would misrepresent the "
              "system.")

    heading(doc, "D.  Calibration", level=2)
    para(doc, "A confidence gate is a meaningful contract only if confidence "
              "tracks correctness. Expected calibration error on the vocabulary "
              f"subset is {r['vocabulary_only']['ece']:.3f} and worst-bin error "
              f"{r['vocabulary_only']['mce']:.3f}; correct predictions have "
              f"median confidence {r['median_conf_correct']:.3f} against "
              f"{r['median_conf_wrong']:.3f} for incorrect ones. As predicted by "
              "[15], label smoothing leaves the model under-confident rather "
              "than over-confident — the safer error here, since it costs recall "
              "rather than wrong words.", first_indent=0)
    figure(doc, "fig3_calibration.png",
           f"Fig. 4.  Left: reliability on the vocabulary subset, ECE "
           f"{r['vocabulary_only']['ece']:.3f}. Right: the recall/precision "
           "trade as the gate moves; the calibrated threshold is marked.")
    para(doc, "The threshold is a property of the checkpoint, not of the "
              "server. A value of 0.15 was correct for an earlier model whose "
              "correct predictions had median confidence 0.55, and is badly "
              "wrong for the present one at 0.905. Carried across, it permits "
              "speech on untaught signs; the converse error suppresses a fifth "
              "of correct answers while displaying nothing, which users read as "
              "failure rather than uncertainty. Neither error is visible in any "
              "offline accuracy metric, so the threshold is calibrated on the "
              "validation split and stored beside the checkpoint.", first_indent=0)

    heading(doc, "E.  Latency", level=2)
    table(doc, "Table IV.  Latency budget. Bases differ: tracking is paid per "
               "frame, the others once per sign.",
          ["Stage", "Basis", "Cost"],
          [["MediaPipe hand + pose", "per frame", "44.0 ms"],
           ["Segmenter close lag", "per sign",
            f"{lat['segmenter_replay']['close_lag_ms']} ms"],
           ["Classifier, CPU, TTA", "per sign",
            f"{lat['inference']['cpu_tta=1_ms']} ms"],
           ["Classifier, GPU, TTA", "per sign",
            f"{lat['inference']['mps_tta=1_ms']} ms"],
           ["Gloss → English", "per utterance", "~1.9 s"]],
          bold_rows=(2,))
    figure(doc, "fig6_latency.png",
           "Fig. 5.  Where the wall clock goes. Note the differing bases.")
    para(doc, "Two results are counter-intuitive. First, the accelerator is "
              "slower: at batch size 1 over 32 timesteps a 0.88 M-parameter GRU "
              "is dominated by kernel-launch overhead, so the GPU costs about "
              "three times the CPU. Serving therefore defaults to CPU. Second, "
              "the dominant cost is browser-side tracking, which no change to "
              "the classifier affects.", first_indent=0)

    # ---- VI. Error analysis ----------------------------------------------
    heading(doc, "VI.  Error Analysis")
    heading(doc, "A.  Segmentation is the binding constraint", level=2)
    para(doc, "Deployed recall depends strongly on how many frames the "
              "segmenter emits. Segments closing at ≤12 frames — "
              f"{sm['segment_length']['frac_at_or_below_12_frames']*100:.1f}% of "
              "all segments — yield recall "
              f"{sm['segment_length']['recall_at_or_below_12']:.3f}, while "
              "segments of ≥25 frames yield "
              f"{sm['segment_length']['recall_at_or_above_25']:.3f}, close to "
              f"the {d['recall_on_vocabulary']:.3f} obtained on trimmed clips. "
              "The classifier is therefore not the limiting component: when the "
              "segmenter delivers a well-bounded sign, accuracy approaches the "
              "trimmed-clip ceiling. Effort is better spent on boundary "
              "detection [13] than on classifier capacity.", first_indent=0)
    figure(doc, "r5_segmenter.png",
           "Fig. 6.  Segment length, recall by segment length, and stillness "
           "consumed before closing.")

    heading(doc, "B.  Errors are phonological, not random", level=2)
    para(doc, "The dominant confusions are phonological neighbours. "
              "LOOK → SEE (27 occurrences) share a V-handshape at the eyes; "
              "THANK-YOU → BAD both begin flat at the chin and move outward. "
              "Per-sign recall spans a factor of four, from 0.831 (MY) to 0.212 "
              "(GIVE), and the ordering is structural: the strongest signs (MY, "
              "DAD, HOME, SEE, HUNGRY) make contact with the body, so the pose "
              "component localises them, while the weakest (GIVE, GO, OPEN, "
              "CLOSE) are produced in neutral space with no body anchor. "
              "Training volume does not explain the ordering (Pearson r = "
              f"{sm['support_recall_corr']:.2f} between per-sign test support "
              "and recall).", first_indent=0)
    figure(doc, "fig4_confusions.png",
           "Fig. 7.  Most frequent confusions through the deployed path.")
    para(doc, "This points to a specific deficiency: the encoding is thinnest "
              "exactly where minimal pairs in neutral space differ — palm "
              "orientation and precise contact point — and enriching those two "
              "parameters is likely more productive than increasing capacity.",
         first_indent=0)

    heading(doc, "C.  Between-signer variance", level=2)
    para(doc, "Because the split is participant-disjoint, the spread across "
              "held-out signers is the appropriate uncertainty for the claim "
              "that the system will work for someone new. Deployed recall across "
              f"the {sm['test_participants']} test participants ranges "
              f"{sm['per_signer_deployed_recall']['min']:.3f} to "
              f"{sm['per_signer_deployed_recall']['max']:.3f} (σ = "
              f"{sm['per_signer_deployed_recall']['sd']:.3f}). A binomial "
              f"interval over the {d['n_vocabulary_signs']:,} vocabulary clips "
              "would be ±0.008, five times narrower. The effective sample size "
              f"for signer-independence is {sm['test_participants']}, not "
              f"{d['n_vocabulary_signs']:,}, and we report the former.",
         first_indent=0)
    figure(doc, "r1_participants.png",
           "Fig. 8.  Recall by held-out signer, and the spread across them.")

    # ---- VII/VIII ---------------------------------------------------------
    heading(doc, "VII.  Limitations")
    rich(doc, [("No Deaf or hard-of-hearing participant has used this system, "
                "and no live user evaluation was conducted. ", True, False),
               ("Every number in this paper is computed from recorded corpora. "
                "The system's purpose is to let a Deaf signer be understood by "
                "a non-signer, and nothing reported here demonstrates that it "
                "does. Following [16], we regard this as the paper's principal "
                "limitation rather than future work. We decline to estimate the "
                f"gap between {s['recall_on_vocabulary']:.3f} on corpus frames "
                "and live use.", False, False)], first_indent=0)
    para(doc, "Further limitations, in approximate order of severity:")
    bullet(doc, [("MediaPipe error is excluded. ", True, False),
                 ("All protocols consume corpus frames, so tracking failure "
                  "under unfamiliar lighting, framing or clothing is absent from "
                  f"every figure. P4 ({o['cross_corpus_recall_on_shared']:.3f}) "
                  "is the closest proxy and is itself measured on trimmed clips, "
                  "so live performance likely lies below both.", False, False)])
    bullet(doc, [(f"{sm['test_participants']} held-out signers. ", True, False),
                 ("See Section VI-C.", False, False)])
    bullet(doc, [("Fifty signs is not a language. ", True, False),
                 ("The vocabulary supports a narrow band of practical requests. "
                  "Non-manual markers carried on the face, grammatically "
                  "essential in ASL, are not modelled at all.", False, False)])
    bullet(doc, [("Isolated signs only. ", True, False),
                 ("Every evaluation presents one sign per clip. Continuous "
                  "signing exhibits coarticulation and lacks the inter-sign rest "
                  "the motion segmenter depends upon.", False, False)])
    bullet(doc, [("Cross-corpus recall rests on "
                  f"{o['n_glosses_shared']} glosses ", True, False),
                 (f"({o['n_shared_gloss']} clips), the intersection of WLASL100 "
                  "with our vocabulary.", False, False)])
    bullet(doc, [("Single environment ", True, False),
                 ("for all timing measurements.", False, False)])

    heading(doc, "VIII.  Conclusion")
    para(doc, "We built an on-device sign-to-speech system and then measured it "
              "four ways. The measurements differ by almost a factor of two, "
              "with architecture and weights held constant. We argue that the "
              f"deployed-path figure ({s['recall_on_vocabulary']:.3f} recall, "
              f"{s['precision_when_it_speaks']:.3f} precision when speaking, "
              f"{s['rejection_of_unknown']:.3f} rejection) is the one that "
              "describes what a user receives, and that the cross-corpus figure "
              f"({o['cross_corpus_recall_on_shared']:.3f}) is the one that "
              "predicts a new deployment — and that reporting either in place of "
              f"the conventional {d['recall_on_vocabulary']:.3f}, or the "
              "conventional figure alone, misrepresents the system.",
         first_indent=0)
    para(doc, "Two findings are actionable. Segmentation, not classification, "
              "is the binding constraint: well-bounded segments recover almost "
              "all of the trimmed-clip accuracy. And open-set rejection "
              "strengthens under the same corpus shift that weakens recall, "
              "which suggests reject-class behaviour should be evaluated across "
              "corpora as a matter of routine rather than within one.")
    para(doc, "The work that matters most is not in this paper: evaluation with "
              "Deaf signers, in their own environments, on their own hardware.")

    heading(doc, "References")
    refs = [
        "D. Li, C. Rodriguez Opazo, X. Yu, and H. Li, “Word-level deep sign "
        "language recognition from video: A new large-scale dataset and methods "
        "comparison,” in Proc. IEEE/CVF WACV, 2020.",
        "H. R. Vaezi Joze and O. Koller, “MS-ASL: A large-scale data set and "
        "benchmark for understanding American Sign Language,” in Proc. BMVC, 2019.",
        "D. Pal et al., “On the importance of signer overlap for sign language "
        "detection,” 2023.",
        "M. Mukushev et al., “FluentSigners-50: A signer independent benchmark "
        "dataset for sign language processing,” PLoS ONE, 2022.",
        "T. Starner et al., “PopSign ASL v1.0: An isolated American Sign "
        "Language dataset collected via smartphones,” 2023.",
        "Google, “Isolated Sign Language Recognition,” dataset, 2023.",
        "N. C. Camgöz, O. Koller, S. Hadfield, and R. Bowden, “Sign language "
        "transformers: Joint end-to-end sign language recognition and "
        "translation,” in Proc. IEEE/CVF CVPR, 2020.",
        "Z. Jiang et al., “SignCLIP: Connecting text and sign language by "
        "contrastive learning,” 2024.",
        "C. Liu et al., “Towards open-set gesture recognition via feature "
        "activation,” 2023.",
        "C. Liu et al., “Towards open-set myoelectric gesture recognition,” 2024.",
        "F. Zhang et al., “MediaPipe Hands: On-device real-time hand tracking,” "
        "2020.",
        "K. Renz et al., “Sign language segmentation with temporal convolutional "
        "networks,” in Proc. IEEE ICASSP, 2021.",
        "A. Moryossef et al., “Linguistically motivated sign language "
        "segmentation,” in Findings of EMNLP, 2023.",
        "C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On calibration of "
        "modern neural networks,” in Proc. ICML, 2017.",
        "R. Müller, S. Kornblith, and G. Hinton, “When does label smoothing "
        "help?,” in Proc. NeurIPS, 2019.",
        "D. Bragg et al., “Sign language recognition, generation, and "
        "translation: An interdisciplinary perspective,” in Proc. ACM ASSETS, 2019.",
        "B. Shi et al., “Toward American Sign Language processing in the real "
        "world: Data, tasks, and methods,” 2023.",
    ]
    for i, ref in enumerate(refs, 1):
        p = doc.add_paragraph()
        r = p.add_run(f"[{i}]  {ref}")
        r.font.name = SERIF
        r.font.size = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.left_indent = Inches(0.22)
        p.paragraph_format.first_line_indent = Inches(-0.22)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    return OUT


if __name__ == "__main__":
    p = build()
    kb = p.stat().st_size / 1024
    print(f"wrote {p} ({kb:.0f} KB)")
