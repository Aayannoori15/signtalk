# Related work for *SignTalk Live*

Eighteen open-access PDFs, each verified by opening it and checking its title
page rather than trusting a search result. All are legitimately free — arXiv
preprints, CVF open access, NeurIPS proceedings, PLOS ONE, and one author's
university copy. None came from behind a paywall.

Grouped by the claim in our paper each one supports, because the useful question
is not "what else exists" but "who do we have to answer to".

---

## 1. The protocol argument — our strongest contribution

This is where the paper has something to say. Prior work has noticed the
problem; nobody has quantified it for isolated ASL recognition with a reject
class.

**`signer_overlap_detection.pdf`** — Pal et al., *On the Importance of Signer
Overlap for Sign Language Detection*, ICASSP 2023.

The closest precedent we have, and the one to position against. They argue
current benchmarks "estimate overly positive results that do not generalize
well due to signer overlap between train and test partitions", quantify it on
the DGS corpus and Signing in the Wild, and release overlap-free partitions.
Their measured relative decrease: **4.17%** and **6.27%**.

Ours is **13.9% relative** (0.812 → 0.699). Two reasons that matters:

- They measure sign *detection* (is someone signing?). We measure isolated
  *recognition* over 50 classes plus a reject class — a harder task where
  signer identity carries more of the signal.
- Their split is a repartition of an existing corpus. Ours holds out whole
  participants on a corpus where the same 21 people sign every word, which is
  the worst case for signer leakage.

Cite this as prior art, then report the larger gap. Do not claim novelty for
noticing the problem — claim it for the magnitude and for the reject class.

**`fluentsigners50_plosone.pdf`** — Mukushev et al., *FluentSigners-50*, PLOS
ONE 2022.

A benchmark designed signer-independent from the start, with splits for signer
independence, age independence, and unseen sentences. Useful as evidence that
the field already treats participant-disjoint evaluation as the correct default
for *dataset construction* — which sharpens our point that individual
recognition papers still often don't.

**`wlasl_li_wacv2020.pdf`** — Li et al., WACV 2020. The benchmark we report
against.

Read §4 for their evaluation protocol before finalising our numbers. Our
WLASL100 top-1 of 0.636 is only comparable to published figures if the split
matches theirs. Their headline is up to 62.63% top-10 on 2,000 glosses; ours is
a different subset and a different k, so the two must never sit in one table
without the protocol named. This is also the source of our "median 6 videos per
gloss" scale claim.

**`msasl_joze_bmvc2019.pdf`** — Vaezi Joze & Koller, *MS-ASL*, BMVC 2019.

The other large ASL benchmark, and the standard second data point. It defines
subset conventions (MS-ASL100/200/500/1000) directly parallel to WLASL100/300,
so it is the natural place to check whether our subset sizes are conventional.

---

## 2. The corpus we actually deploy on — **a citation trap, read this**

**`popsign_asl_neurips2023.pdf`** — Starner et al., *PopSign ASL v1.0*, NeurIPS
2023 Datasets & Benchmarks.

⚠️ **This is not the dataset we train on, and citing it as if it were would be
a real error.** I checked the PDF:

| | PopSign ASL v1.0 | the Kaggle corpus we use |
|---|---|---|
| signers | **47** | **21** |
| examples | ~210,000 video | ~100,000 landmark sequences |
| form | 1944×2592 video | pre-extracted MediaPipe landmarks |

Our `build_asl50.py` splits over 21 participants, which matches the Kaggle
*Google — Isolated Sign Language Recognition* (GISLR) corpus, not PopSign v1.0.
The two are related — same PopSign project, Georgia Tech and the Deaf
Professional Arts Network, same 250-sign vocabulary — but they are different
artefacts.

Cite PopSign for the vocabulary's provenance and the project context, and cite
the Kaggle competition corpus for what we trained on. Say plainly that we use
the released landmark data rather than video. A reviewer who knows this
literature will check.

Its Table 1 is also a ready-made isolated-sign dataset comparison (ISL, LSA64,
LSE-Sign, LSFB-ISOL, BosphorusSign, AUTSL) — a good skeleton for our related-work
table, with signer counts per corpus already tabulated.

---

## 3. The reject class

Our `unknown` class is the least conventional thing in the system and needs
grounding in the open-set literature, because "we added a reject class" is not
a contribution on its own.

**`openset_gesture_faem_opl.pdf`** — Liu et al., *Towards Open-set Gesture
Recognition via Feature Activation Enhancement and Orthogonal Prototype
Learning*.

**`openset_myoelectric_dual_perspective.pdf`** — Liu et al., *Towards Open-Set
Myoelectric Gesture Recognition via Dual-Perspective Inconsistency Learning*.
(Search engines index this as "PredIN"; the PDF's own title is the longer one.
Use the title in the PDF.)

Both are sEMG rather than vision, so they are related-work citations, not
baselines. What they give us is the *framing*: open-set recognition means
"reject samples from classes absent during training while keeping closed-set
accuracy", and the field's standard move is a dedicated rejection mechanism
rather than a background class.

We do the opposite — an explicit `unknown` class trained on held-out signs. Our
paper should say why: we know the deployment vocabulary is exactly 50 signs, and
we have abundant out-of-vocabulary data from the same 250-sign corpus, so a
background class is trainable here in a way it usually isn't. That is a
defensible design choice, but only if we state the alternative and the reason.

These papers also justify our metric choice. They make the standard argument
that closed-set accuracy is the wrong headline under open-set conditions —
exactly why we report recall / rejection / precision from `eval_daily.py`
instead of raw accuracy.

---

## 4. Gloss → English

**`slt_camgoz_cvpr2020.pdf`** — Camgöz et al., *Sign Language Transformers*,
CVPR 2020.

The standard citation for the recognition→translation split, and the one that
establishes gloss as a useful mid-level representation (they report 21.80 vs
9.58 BLEU-4 on PHOENIX14T). Our architecture is the two-stage version they
argue against — they train jointly end-to-end, we recognise glosses then
translate with a local LLM.

We should acknowledge that directly. Our justification is not accuracy, it's
deployment: the system must run offline on a laptop, and we have no parallel
gloss/English training corpus for a 50-sign everyday vocabulary. That is an
honest engineering reason, and stating it pre-empts the obvious reviewer
question.

**`signclip.pdf`** — Jiang et al., *SignCLIP*. Contrastive text–sign alignment;
useful as the modern contrast to both our approach and Camgöz's, and for
positioning our work as deployment-focused rather than
representation-learning-focused.

---

## 5. The real-time claim

**`mediapipe_hands.pdf`** — Zhang et al., *MediaPipe Hands: On-device Real-time
Hand Tracking*.

Cites the tracker our whole front end depends on, and supports the latency
section: our measurement that MediaPipe in the browser costs ~44 ms/frame while
the classifier costs 4.7 ms is a claim about *their* system, so it needs their
paper next to it. Their on-device framing is also the precedent for our
counter-intuitive finding that the CPU beats MPS at batch 1.

---

## 6. Segmentation — deciding where a sign starts and stops

This was the biggest hole in the bibliography relative to how much the system
leans on it. Our motion-energy segmenter is the reason live accuracy drops from
0.636 offline to 0.461, and it previously cited nobody.

**`segmentation_renz_tcn_icassp2021.pdf`** — Renz et al., *Sign Language
Segmentation with Temporal Convolutional Networks*, ICASSP 2021 (VGG, Oxford).

The state of the art to measure ourselves against. They locate sign boundaries
with 3D CNN representations and iterative temporal refinement, and explicitly
demonstrate "the ability to generalise to new signers, languages and domains" —
the same generalisation concern our participant-disjoint split is about.

Our segmenter is a motion-energy heuristic: far simpler, and demonstrably
worse. **Do not hide that.** The right framing is that we chose a heuristic for
latency (it costs ~2.5 frames of lag and no parameters, against a 3D CNN), and
that our measured 0.636 → 0.461 drop *quantifies what the heuristic costs*.
Presented that way, a weakness becomes a measurement — which is the same move
that makes the leakage result work.

**`segmentation_moryossef_linguistic.pdf`** — Moryossef et al.,
*Linguistically Motivated Sign Language Segmentation*, 2023.

Segments into both individual signs and phrases. Two things directly useful:
they replace IO tagging with BIO tagging to handle continuous signing, and they
use optical flow to capture prosody, on the grounds that prosody marks phrase
boundaries. Our segmenter's adaptive motion threshold is a crude version of the
same intuition — motion energy *is* a prosodic cue. Worth saying so; it turns
an ad-hoc heuristic into a linguistically motivated one.

---

## 7. Calibration — the confidence threshold

**`label_smoothing_muller_neurips2019.pdf`** — Müller, Kornblith & Hinton,
*When Does Label Smoothing Help?*, NeurIPS 2019.

**This one explains a result we already observed but could not account for.**
We noted that our WLASL model's *correct* predictions sit at a median
confidence of only 0.55, and treated it as a quirk to be worked around. Müller
et al. give the mechanism: label smoothing "prevents the network from becoming
over-confident" and measurably improves calibration.

So our low confidences are not a defect, they are the documented behaviour of
the loss we chose. That reframes the whole threshold section: we are not
patching a broken model, we are calibrating a deliberately smoothed one. Cite
this next to the 0.55 figure.

**`calibration_guo_icml2017.pdf`** — Guo et al., *On Calibration of Modern
Neural Networks*, ICML 2017.

The standard reference (thousands of citations) for the fact that modern
networks are poorly calibrated, and for **temperature scaling** as the usual
fix. We should acknowledge temperature scaling as the conventional approach and
say why we instead pick a threshold on the validation split: our decision is not
"what is the true probability" but "should the system speak", which is a
threshold on a downstream action, not a probability correction. Reviewers will
ask why we didn't just use temperature scaling, so answer it in advance.

---

## 8. Deaf-centred design — read this before writing the introduction

**`bragg_interdisciplinary_assets2019.pdf`** — Bragg et al., *Sign Language
Recognition, Generation, and Translation: An Interdisciplinary Perspective*,
ASSETS 2019. **Best Paper.**

Worth noting who wrote it: the author list includes Gallaudet University — the
Deaf university — alongside Microsoft Research, RIT, Boston University and
Maryland. It is not hearing researchers describing Deaf needs from outside.

If you read one paper in this folder for the *framing* rather than the method,
read this. Its argument is that sign language work needs computer vision,
graphics, NLP, HCI, linguistics **and Deaf culture**, and that research
"occurs in separate disciplinary silos" — a paper that is only the CV part is
the exact failure mode it names. It ends with a call to action for the field.

**`deaf_users_ipa_input.pdf`** — *Assessment of Sign Language-Based versus
Touch-Based Input for Deaf Users Interacting with Intelligent Personal
Assistants*. Empirical work on what Deaf users actually want from this kind of
system, rather than what engineers assume.

**`asl_real_world_data_tasks_methods.pdf`** — Bowen Shi, *Toward American Sign
Language Processing in the Real World*. Note this is a **206-page PhD thesis**,
not a paper — good background reading on the real-world gap, but cite its
underlying publications rather than the thesis itself.

### The uncomfortable part

A 2026 survey found substantial skepticism of sign language technology within
the Deaf community, including the criticism that such tools are built "as vanity
projects by hearing dilettantes with no understanding of the deaf community",
and that historically this work has been done without Deaf collaboration.

Our project is currently in that category: we have not consulted any Deaf
signer, and every number we report comes from a corpus rather than a user. That
is a real limitation and the paper is stronger for stating it plainly in the
limitations section than for leaving a reviewer to notice it. The honest claim
is that we built and measured a pipeline, not that we built something a Deaf
person has found useful — those are different claims, and only the first is
supported by our evidence.

Note also that the corpus signers are Deaf adults for whom ASL is their primary
language. Credit that in the data section.

---

## Remaining gaps

Down from four to one and a half:

1. **A general SLR survey** — partly covered by
   `survey_visual_slr_modality_review.pdf` (Seddik & Ben Amara, a 59-page
   modality-based review), but it is a book chapter rather than a recent
   conference survey. Adequate for now.
2. **A live user study.** Not a bibliography gap — an evidence gap. Everything
   we report is offline or replayed. If there is time before submission, even
   three signers in front of the camera would let us say something about real
   use rather than about held-out clips.

Item 2 is the one that would most change how the paper reads.

## On IEEE

Nothing here needed it. The one ICASSP paper in the set (signer overlap) is on
arXiv in full. If a specific IEEE-only paper turns out to be necessary, pull it
manually through the library proxy in a browser — not with a script, since
automated bulk retrieval from IEEE Xplore is what gets an institution's whole IP
range blocked.
