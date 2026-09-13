# CLAUDE.md — SignTalk Live

Guidance for any agent working in this repo. Read this before changing the
recognition pipeline.

## What this project is

A research prototype for the paper *SignTalk Live*. Camera → landmarks →
sign classifier → text buffer → local Piper TTS, so a Deaf or non-speaking
signer can be heard by someone who does not sign.

There is **one recognition path**, and it is word-level:

| unit | dataset | features | model | commit rule |
|---|---|---|---|---|
| one clip | Google ASL Signs (50 everyday words + reject) | 32×150 clip tensor | BiGRU + attention pooling | motion segmenter closes the sign |

A fingerspelling path over the ASL Alphabet existed and **was removed**: the
product is 50 everyday words, and a per-frame letter classifier shared nothing
with the word path but `landmarks_to_vector`. Do not reintroduce it. WLASL is
kept as a *benchmark and out-of-vocabulary corpus only* — it is never served.

A word-level sign is defined by handshape **and** location **and** movement.
Classifying a single frame therefore cannot work for words, no matter how the
classifier is tuned. If you find yourself tuning the word model on per-frame
samples, stop — that is the bug the pipeline was rebuilt to remove.

Recognised glosses are not the output. ASL gloss order is not English word
order, so a final stage composes the glosses into one English sentence with a
local Ollama model before Piper speaks it (`backend/gloss_to_text.py`). It is
local for the same reason the TTS is: the system must work offline.

## Layout

```
src/
  features.py        63-D hand vector, 150-D frame vector, clip pooling, mirror
  holistic.py        two hands + upper-body pose (word path)
  wlasl_index.py     reads the HF samples.json: labels, video ids, signer boxes
  extract_clips.py   WLASL videos -> data/wlasl<N>_clips.npz
  augment.py         mirror / temporal jitter / spatial jitter / noise
  models/temporal.py SignGRU (BiGRU + attention pooling)
  train_clips.py     trains baseline + temporal, video-disjoint metrics
  eval_leakage.py    frame-split vs video-split comparison
  segmenter.py       motion-energy sign segmentation for live use
  infer.py           WordRecognizer — the only supported way to load sign_gru.pt
  bench_latency.py   server-side latency budget: inference, segmenter, compose
  build_sign_guides.py  decodes training clips back into drawable skeletons
  eval_serving.py    the deployed path: segmenter + threshold + reject
  eval_openset.py    cross-corpus rejection, on signs never taught
  eval_reliability.py  calibration (ECE/MCE) and the threshold sweep
  make_figures.py    every paper figure, from the JSON reports
backend/  FastAPI app (both modes over one WebSocket) + Piper TTS
          gloss_to_text.py  ASL gloss -> English, via local Ollama
frontend/ single-page demo, MediaPipe in the browser
          sign_guides.json  generated; the how-to-sign animations
pipelines/ mac + jetson runners
scripts/  _env.sh picks the interpreter; everything else sources it
```

## Commands

```bash
bash scripts/extract_words.sh                 # WLASL100 -> data/wlasl100_clips.npz  (~60 min)
GLOSSES=300 bash scripts/extract_words.sh     # WLASL300
bash scripts/train_words.sh                   # -> models/sign_gru.pt + models/metrics.json
bash scripts/eval_leakage.sh                  # -> models/leakage_report.json
bash scripts/bench_latency.sh                 # -> models/latency_report.json
bash scripts/build_guides.sh                  # -> frontend/sign_guides.json
bash pipelines/mac/run.sh                     # demo on http://127.0.0.1:8000
```

Never hardcode a Python path in a new script — `source scripts/_env.sh` and use
`$PY`. It selects the first interpreter that can import numpy + cv2 + mediapipe
(here: conda `base`, `/opt/anaconda3/bin/python`), so the scripts work whether or
not an env is activated.

## Invariants

**1. Splits are video-disjoint.** Frames from one video are near-duplicates. A
random split over frames puts copies of each test frame into training and
reports memorisation as accuracy. Every reported number comes from
`split_by_video()` in `src/wlasl_index.py` and is scored per video. Never call
`train_test_split` on frames.

**2. Training and inference share one feature function.** `encode_frame()` is
called by both `src/extract_clips.py` and `backend/app.py`. If you change the
frame layout you must change `FRAME_DIM`, the slice constants, `mirror_clip()`,
the frontend's `POSE_KEEP`, and re-extract. A silent mismatch here costs most of
the accuracy and is invisible in offline metrics.

**3. Both hands and pose, always.** Roughly half of WLASL glosses are two-handed,
and location on the body (forehead vs chin vs chest) is a phonological contrast.
`num_hands=1` or dropping pose collapses distinct signs onto each other.

**4. Sample the whole clip.** WLASL videos run ~70 frames; the first ~30 are
mostly rest pose. `read_indices()` spreads the decoded frames across the video.

**5. `landmarks_to_vector` must copy its input.** `np.asarray` does not copy an
array that is already float32, and the in-place wrist subtraction would zero the
caller's wrist landmark — which `encode_frame` still needs for hand position.
This was a live bug; the fix has a comment on it, keep it.

**6. MediaPipe VIDEO-mode timestamps increase for the lifetime of the
landmarker**, not per clip. `HolisticTracker.reset_time()` jumps the clock
forward rather than back to zero.

**7. `with_velocity()` differences the TIME axis, not axis 0.** Both callers
pass a *batch* of clips, `(B, T, D)`. Differencing axis 0 there subtracts one
clip from an unrelated other clip, and for the `B=1` batch that inference builds
it leaves the entire velocity half exactly zero — so the model trained on
cross-clip noise and served on zeros, on a task where movement is the thing that
distinguishes one sign from another. Fixed; covered by a test. Changing this
function means retraining.

**8. Normalise with `feature_stats()`, never a raw `std()`.** Dims 0-2 and 64-66
are a wrist-centred block's own wrist and are exactly zero, so their unfloored
sd is ~0. Dividing augmentation noise by it produced inputs of magnitude 1e4 and
pinned the model at chance while the same pipeline without augmentation reached
54%. `feature_stats` floors sd, and augmentation leaves `CONSTANT_DIMS` alone.
Both are covered by tests.

**9. The confidence threshold belongs to the checkpoint, not the server.**
`WORD_CONF_MIN` does not transfer between models. Correct predictions sit at
median confidence 0.55 for the WLASL model and 0.905 for ASL-50, so the 0.15
tuned for the former lets the latter speak on signs it was never taught, and
the 0.372 calibrated for the latter would suppress a fifth of the former's
correct answers. **Neither error is visible in any offline accuracy metric.**
`src/calibrate_conf.py` measures it on the *validation* split and writes
`conf_calibration.json` beside the checkpoint; `scripts/promote.py` copies the
two together; `backend/app.py` reads the sidecar, falls back to 0.15, and still
honours the environment override. Re-run it whenever the model, the class count
or the loss changes. Covered by a test — do not turn it back into a literal.

## Reporting results

- Quote top-1 **and** top-5 on WLASL100/300; the field reports both.
- Always print chance (1/N) next to the accuracy.
- Numbers from the old frame-level protocol are not comparable to these and must
  not appear in the same table without the protocol named. `models/leakage_report.json`
  measures that gap on this data.
- The old README claims (96.4% accuracy, 44.5% on WLASL) came from the leaky
  protocol. Do not carry them into the paper.
- Report the **deployed-path** numbers (`src/eval_serving.py`) next to the
  trimmed-clip ones. A classifier benchmark skips the segmenter and the
  threshold, which together cost 0.130 recall — more than the split does.

## The deployed model is ASL-50, not WLASL100

WLASL100 is the benchmark the paper reports against. It is **not** what the
demo serves. A signer in front of the camera has no reason to sign WLASL's
dictionary-sampled glosses, so the deployed model covers the 50 everyday signs
someone would use to be understood (Google ASL Signs corpus) plus an explicit
`unknown` reject class. Both paths stay in the repo; keep their numbers apart
and always say which one a figure came from.

**Its split is participant-disjoint, which is stronger than video-disjoint.**
This corpus records one person signing many words, so a video-level split still
lets the model study every test signer's hands, build, camera and lighting.
Held-out *signers* is the only protocol that answers the demo's actual question.
`signer_split()` in `src/build_asl50.py`. Never report the `--mode clip` build
as the model's accuracy — it exists solely for the matched comparison
`scripts/promote.py` needs.

That comparison has now been run on identical data, and it measures the same
kind of inflation `eval_leakage.py` measures for WLASL:

| protocol | recall on vocabulary |
|---|---|
| random split over clips (weak) | 0.812 |
| participant-disjoint (reported) | 0.699 |

**1.16x**, milder than WLASL's 1.49x because the split is the only thing that
differs here — the same 21 people sign both sides, so what leaks is signer
identity rather than duplicate frames.

**Both builds must use the same `--cap`.** `cap_per_gloss` exempts `unknown` on
purpose, which was right while the download was partial. Against the finished
download `--cap 40` keeps all 4,588 unknowns while cutting each named sign from
~377 clips to 40, so the reject class goes from 19.5% of training to 69.6% and
the model learns to refuse: an earlier capped comparison scored 0.386 and lost
the promotion vote, with 189 of its 215 vocabulary errors being `unknown`
rather than a wrong word. Uncapped, the same configuration scores 0.812. A cap
on one side of the comparison and not the other is not a protocol-matched
comparison. `scripts/overnight.sh` now takes one `CAP` for both.

### Current results (51 classes, participant-disjoint, chance = 0.0196)

| metric | value |
|---|---|
| top-1 / top-5 | **0.689** / **0.913** |
| top-1 without mirror-TTA | 0.679 |
| validation top-1 | 0.730 |

23,494 clips, n_test = 4,534. Source of truth: `models/asl50/metrics.json`.

Accuracy is the wrong headline for a model with a reject class — the reject
class is the largest one, so answering `unknown` to everything scores well and
is useless. Report `src/eval_daily.py`'s numbers instead
(`models/asl50/report.json`):

| metric | value |
|---|---|
| recall on vocabulary | 0.699 |
| top-3 on vocabulary | 0.868 |
| rejection of unknown | 0.645 |
| precision when it speaks | 0.736 |
| speaks on | 0.769 of inputs |

Precision is the number that decides whether the demo reads as working or as
babbling: a wrongly spoken word costs more than a missed one.

### The UI has to show the vocabulary, not just enforce it

A reject class is only half an answer. The model refusing a sign is correct
behaviour, but to the user it is indistinguishable from the model being broken:
they cannot tell whether they signed it wrong or the word is simply outside the
50. The demo therefore shows the vocabulary and an animation of each sign
(`src/build_sign_guides.py` -> `frontend/sign_guides.json`, rebuilt with
`bash scripts/build_guides.sh`).

The animations are decoded from the **training clips themselves** rather than
drawn or linked from a dictionary. That is the whole point: a stock
illustration is some other signer's regional variant, so it would teach the
user a production this model then rejects, and nothing would ever flag the
mismatch. Decoding the medoid clip of each class shows the variant the model
was actually taught.

This makes the guides an inverse of `encode_frame`, which puts them under
invariant 2 — change the frame layout and they silently draw a body out of what
is now hand data. `tests/test_sign_guides.py` round-trips encode -> decode and
checks the guide vocabulary equals the checkpoint's classes, because a
promotion that adds or renames a sign otherwise leaves the UI offering a word
the model no longer knows. **Re-run `build_guides.sh` after every promotion.**

Two decisions worth keeping:

- **One framing for all 50 signs, never a per-sign autofit.** Location on the
  body is a phonological contrast — `mom` is the chin, `dad` the forehead, and
  they differ in nothing else. Rescaling each sign to fill its box would erase
  exactly the feature invariant 3 exists to preserve.
- **The box is set by the hands and head, not by all landmarks.** Elbows swing
  much wider than the signing space, so letting them set the width shrinks the
  hands to a smudge.

Absolute hand size is not recoverable — `landmarks_to_vector` normalises it
away — so the guide redraws hands at a fixed 0.45 shoulder-widths. Everything a
learner needs (handshape, both hands, location, movement) does survive, because
those are the things the feature was built to keep.

`sign_guides.json` is generated but **committed**, unlike every other derived
artifact: `data/*.npz` is gitignored, so a fresh clone cannot rebuild it, and
the frontend hard-depends on it. It is 1.6 MB of coordinates and gzips to 241
KB, which is why `backend/app.py` mounts `GZipMiddleware`.

## Current results (WLASL100, video-disjoint, per video, chance = 0.01)

| model | top-1 | top-5 |
|---|---|---|
| pooled RF + MLP ensemble (the paper's model, clip-pooled features) | 0.401 | 0.742 |
| frame model + per-video vote | 0.493 | — |
| **temporal BiGRU + attention** | **0.636** | **0.857** |
| temporal BiGRU, no augmentation (ablation) | 0.594 | 0.793 |
| temporal BiGRU, before the `with_velocity` fix | 0.618 | 0.848 |

n_test = 217, so the standard error is ~0.033. The augmented and non-augmented
temporal models are **not** separated by that margin, and neither is the
velocity fix on test — it is separated on validation (0.645 -> 0.705), which is
the larger split and the honest way to report it. The temporal-vs-pooled gap
(+0.235) is well outside the error. Source of truth: `models/metrics.json`.

Leakage measurement (`models/leakage_report.json`), same features, same data:

| protocol | top-1 |
|---|---|
| A — random split over frames (the original protocol) | 0.737 |
| B — video-disjoint, scored per video | 0.493 |

**1.49x inflation** from the split alone. The original pipeline's inflation was
larger still, because it also had 1,992 classes with a median of 6 videos each.

### Live path (replayed WLASL test videos through the WebSocket)

Note: `bench_latency.sh` replays the *extracted clips* through the segmenter and
model only — it does not re-run MediaPipe — and scores 0.461 top-1 / 0.636 top-3
that way, against 0.636 offline. The gap is the segmenter choosing its own
boundaries, the same effect the WebSocket replay below measures end to end.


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

### Latency budget (server side)

`models/latency_report.json`, from `bash scripts/bench_latency.sh`. This is the
server; MediaPipe in the browser costs ~44 ms/frame on top and is unchanged by
anything here.

| stage | cost | note |
|---|---|---|
| word inference, CPU, mirror-TTA | **4.7 ms** | was 27.4 ms on MPS |
| segmenter close lag | **2.5 frames / ~108 ms** | stillness needed before a sign is emitted |
| gloss -> English (Ollama, warm) | **~0.7 s** | 61 s if the weights are not resident |
| Piper TTS | off the event loop | queued in a worker thread |
| MediaPipe, in the browser | ~44 ms/frame | the real bottleneck; now asks for the GPU delegate |

Three things about this are counter-intuitive enough to be worth stating:

- **The accelerator is slower here.** At batch 1 over 32 timesteps a ~0.9M-param
  GRU is dominated by kernel-launch overhead, so MPS costs 4x what the CPU does.
  `serving_device()` defaults to CPU; training still uses `pick_device()`.
- **Ollama must be pinned.** A cold `generate` spends 61 s loading weights. The
  server warms the model in a background thread at startup and sends
  `keep_alive`, or the first sentence a user speaks looks like a hang.
- **Prompt length is paid per sentence.** Ollama's KV cache only helps on an
  exact repeat, so the few-shot block is re-evaluated every call: 258 tokens
  cost 2.4 s, 189 cost 1.8 s. Zero-shot got to 1.2 s but stopped translating.

MediaPipe defaults to the WASM/CPU delegate, which is where most of the wall
clock actually goes — an order of magnitude more than the classifier. The
frontend now requests `delegate: "GPU"` and falls back to CPU if the browser
refuses, and the diagnostics panel reports the per-stage cost and which delegate
was granted, so "it feels slow" can be attributed rather than guessed at.

The demo also answers *during* a sign: `PREVIEW_EVERY` frames, the open buffer is
classified and sent as `word_preview`, shown dimmed and never committed to the
buffer. At 4.7 ms a preview costs under 3% of a core and it is what removes the
"nothing is happening" feel while a sign is in progress.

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

## Scale reality

The local WLASL mirror has 11,980 videos over 2,000 glosses — a **median of 6
videos per gloss**. Training 2,000-way on that is not a tuning problem, it is a
data problem. WLASL100 (1,120 videos) and WLASL300 (2,828) are the standard
benchmarks; use them and say which one a number came from.

## Style

- Small, dependency-light modules; `from __future__ import annotations`.
- Comments explain *why* a choice was made, especially where a simpler-looking
  alternative is wrong. Do not narrate what the code already says.
- Prefer extending `features.py` over adding a parallel feature path.
