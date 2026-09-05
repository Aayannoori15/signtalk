# prompt.md — working brief for continuing SignTalk Live

Hand this file to the next session (Sonnet is fine for everything below).
`CLAUDE.md` holds the durable rules; this file holds the current state and the
next moves.

---

## 1. Where the prototype actually stood

The trained model reported **44.5% on 1,992 WLASL glosses** and behaved far
worse live. Four separate causes, all structural rather than tuning:

1. **Wrong unit of classification.** `src/extract_landmarks_wlasl.py` wrote one
   sample per *frame* and labelled it with the video's gloss. A word-level sign
   is handshape + location + movement over time; a single frame carries none of
   the movement. Two signs that pass through the same pose were indistinguishable.
2. **Leaky evaluation.** `src/train.py` called `train_test_split` on those
   frames, so near-identical frames of every test video were also in training.
   The 44.5% measured memorisation of individual videos.
3. **Half the signal discarded.** `num_hands=1` and no pose: about half of WLASL
   glosses are two-handed, and wrist-centred normalisation deletes *where* on the
   body the sign is made — which is exactly what separates e.g. father/mother.
4. **Only the first 30 frames** of each ~70-frame video were read, so most
   samples came from the signer's rest pose before the sign began.

Plus a latent bug: `landmarks_to_vector` mutated its input array in place
(`np.asarray` does not copy float32), zeroing the caller's wrist landmark.

And a scale problem no model can fix: the local mirror has **11,980 videos over
2,000 glosses, median 6 videos per gloss**. 2,000-way classification is not
reachable from that. WLASL100 / WLASL300 are the standard benchmarks.

## 2. What has been rebuilt

- `src/wlasl_index.py` — reads WLASL labels, **video ids**, signer boxes and
  frame counts straight from the HF `samples.json` (no FiftyOne boot needed);
  builds WLASL-N subsets and **video-disjoint, gloss-stratified** splits.
- `src/holistic.py` — two hands + upper-body pose (nose, shoulders, elbows).
- `src/features.py` — new 150-D frame vector: per hand a wrist-normalised
  *shape* block **and** a body-anchored *position* block, plus pose anchors and
  presence flags. Coordinates are expressed in a shoulder-centred, shoulder-width
  frame, so location is scale- and distance-invariant. Also `resample_clip`,
  `with_velocity`, `pool_clip_features`, `mirror_clip`.
- `src/extract_clips.py` — one sample per video, frames spread across the whole
  clip, signer-box crop, multiprocess.
- `src/models/temporal.py` — `SignGRU`: BiGRU + attention pooling (~1M params).
- `src/augment.py` — mirror (left/right-dominant signers), temporal jitter,
  spatial jitter, frame dropout, coordinate noise.
- `src/train_clips.py` — trains the pooled RF+MLP baseline *and* the temporal
  model on the same split; reports top-1/top-5 per video; writes `metrics.json`.
- `src/eval_leakage.py` — trains one model per protocol and reports both numbers,
  so the paper can state the inflation factor instead of asserting it.
- `src/segmenter.py` + `src/infer.py` + `backend/app.py` + `frontend/index.html`
  — live word mode: motion energy opens and closes a sign, the closed segment is
  classified as a clip. Letter mode is untouched and still works.

## Current results (WLASL100, video-disjoint, per video, chance = 0.01)

| model | top-1 | top-5 |
|---|---|---|
| pooled RF + MLP ensemble (the paper's model, clip-pooled features) | 0.401 | 0.742 |
| frame model + per-video vote | 0.493 | — |
| **temporal BiGRU + attention** | **0.618** | **0.848** |
| temporal BiGRU, no augmentation (ablation) | 0.608 | 0.783 |

n_test = 217, so the standard error is ~0.033. The augmented and non-augmented
temporal models are **not** separated by that margin; the temporal-vs-pooled gap
(+0.217) is. Source of truth: `models/metrics.json`.

Leakage measurement (`models/leakage_report.json`), same features, same data:

| protocol | top-1 |
|---|---|
| A — random split over frames (the original protocol) | 0.737 |
| B — video-disjoint, scored per video | 0.493 |

**1.49x inflation** from the split alone. The original pipeline's inflation was
larger still, because it also had 1,992 classes with a median of 6 videos each.

Two bugs were found and fixed while producing these numbers, both of which
silently pinned the temporal model at chance:

* augmentation perturbed dims that are zero by construction (a wrist-centred
  block's own wrist), and the normalisation divided by their ~0 standard
  deviation, yielding network inputs of magnitude 1e4;
* the validation fallback selected the best epoch on the test split when no val
  split existed — model selection on test.

Both are now guarded by tests in `tests/test_invariants.py`.

### Live path (replayed WLASL test videos through the WebSocket)

25 held-out videos driven frame-by-frame through MediaPipe -> the browser's
message format -> the motion segmenter -> the model:

| | top-1 | top-3 | produced a prediction | inference |
|---|---|---|---|---|
| live replay | 12/25 (0.48) | 17/25 (0.68) | 25/25 | ~29 ms |

Live top-1 sits below the offline 0.618 because the segmenter chooses its own
boundaries rather than being handed the trimmed clip. Two defects found by this
test and fixed: fixed motion thresholds opened a segment on 76% of frames and
closed one on 5% (so a sign was opened and never ended — 1 of 12 videos yielded
anything), and there was no flush on Stop. Thresholds are now adaptive to the
stream's own motion, and `flush()` always returns something to classify.

### Confidence thresholds must be calibrated, not guessed

`WORD_CONF_MIN` gates whether a recognised gloss reaches the user. The model is
trained with label smoothing over 100 classes, so its confidences are low by
construction: a **correct** prediction has median confidence 0.55 but a 25th
percentile of 0.37. The original guessed threshold of 0.35 therefore discarded
**20% of all correct answers** and rendered nothing in their place, which the
user experiences as "no words are showing" rather than "low confidence".

It is now 0.15 (3% of correct answers below the line), overridable via the
`WORD_CONF_MIN` environment variable, and a below-threshold gloss is shown
dimmed and marked "unsure" rather than hidden. Re-measure this whenever the
model, the class count or the loss changes:

    thresh 0.15 -> keeps 196/217, suppresses  3% of correct
    thresh 0.35 -> keeps 138/217, suppresses 20% of correct
    thresh 0.50 -> keeps  91/217, suppresses 44% of correct

The demo page now surfaces its own failures: a diagnostics strip (hand/pose
detected, frames sent, live segment length, fps) and an error banner. A camera
permission denial or a thrown frame-loop exception used to leave the page
sitting on "loading MediaPipe..." forever with no explanation.

## 3. Run order

```bash
bash scripts/extract_words.sh      # -> data/wlasl100_clips.npz   (~60 min, one time)
bash scripts/train_words.sh        # -> models/sign_gru.pt, models/metrics.json
bash scripts/eval_leakage.sh       # -> models/leakage_report.json
bash pipelines/mac/run.sh          # demo, word mode is the default
```

## 4. Next moves, highest value first

**A. Report WLASL300 as well as WLASL100.**
`GLOSSES=300 bash scripts/extract_words.sh && GLOSSES=300 bash scripts/train_words.sh`.
Two operating points make a much stronger results section than one.

**B. Ablation table — this is the paper's real contribution.**
Retrain with one component removed at a time and tabulate top-1/top-5:
one hand only · no pose (shape-only features) · no velocity channel · mean
pooling instead of attention · no augmentation · pooled ensemble instead of the
sequence model. Every row is already a flag or a one-line change; add a
`--ablate` argument to `src/train_clips.py` rather than forking the file.

**C. Confusion analysis.** Dump the top-20 confused gloss pairs from the test
set and check them against ASL phonology (same handshape, different location or
movement). This is the figure that shows the model learned something structured.

**D. Latency and footprint on both targets.** Measure end-to-end ms and FPS for
the word path on macOS and Jetson AGX Orin, as `pipelines/jetson/camera_eval.py`
already does for letters. Port that script to word mode.

**E. Signer-disjoint split for the letter path.** ASL Alphabet images are
consecutive frames of a few sessions per class, so the ~98% random-split number
is optimistic for the same reason the WLASL one was — just less extreme. Group
images by source folder/session and re-report. Cheap, and it removes the last
unqualified accuracy claim from the paper.

**F. Then, and only then, consider a bigger model.** A small Transformer encoder
or ST-GCN over the landmark graph is the natural next step, but with ~700
training clips the gain will come from data and augmentation before capacity.

## 5. Rules for the results section

- Never place an old frame-split number beside a video-split number without
  naming both protocols. The README's 96.4% and the 44.5% WLASL figure came from
  the leaky protocol and must not be carried forward.
- Print chance (1/N) beside every accuracy.
- Report top-1 and top-5; state the subset (WLASL100 / WLASL300) every time.
- The letter path (ASL Alphabet) and the word path (WLASL) are different tasks.
  Keep them in separate tables.

## 6. Ready-to-paste prompts

> Add a `--ablate` flag to `src/train_clips.py` supporting
> `one_hand,no_pose,no_velocity,mean_pool,no_augment`, each zeroing or bypassing
> the relevant part of the feature vector or training loop. Run every ablation on
> `data/wlasl100_clips.npz`, and write `models/ablation.json` plus a markdown
> table. Keep the video-disjoint split fixed across runs.

> Write `src/analyze_confusions.py`: load `models/sign_gru.pt`, score the test
> split of `data/wlasl100_clips.npz`, and report the 20 most-confused gloss pairs
> with counts and per-class recall. Save a confusion heatmap to `paper/figs/`.

> Port `pipelines/jetson/camera_eval.py` to word mode: use `HolisticTracker`,
> `SignSegmenter` and `WordRecognizer`, log per-segment latency to CSV, keep the
> existing keyboard controls and Piper output.
