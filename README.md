# SignTalk Live

Camera → hand/body landmarks → sign classifier → gloss buffer → **local** LLM
sentence → **local** Piper neural TTS. A research prototype so a Deaf or
non-speaking signer can be heard by someone who does not sign, with no cloud
service in the loop.

The system has **two recognition paths**, trained on different data and using
different units of classification.

| | **letter path** | **word path** |
|---|---|---|
| unit | one video frame | one clip (a whole sign) |
| dataset | ASL Alphabet images | WLASL (Voxel51 mirror) |
| landmarks | 1 hand, 21 points | 2 hands + upper-body pose |
| features | 63-D wrist-normalised | 32 × 150-D clip tensor |
| model | 0.4·RF + 0.6·MLP ensemble | BiGRU + attention pooling |
| commit | hold a handshape ~0.45 s | motion segmenter closes the sign |

They are separate tasks and their accuracies are never comparable.

---

## Why the word path is not "the letter path with more classes"

A fingerspelled letter is a static handshape, so one frame is a complete
observation. A word-level sign is **handshape + location + movement**, so one
frame is not. The word path therefore:

* classifies **whole clips**, not frames;
* keeps, per hand, both a wrist-normalised *shape* block (**what** the handshape
  is) and a shoulder-anchored *position* block (**where** on the body the sign is
  made) — location is phonemic in ASL;
* tracks **both** hands, since roughly half of WLASL glosses are two-handed;
* samples frames across the **whole** video, not just its lead-in;
* is evaluated on a **video-disjoint** split and scored per video.

That last point matters most. Frames from one video are near-duplicates, so a
random split over frames places copies of each test frame into training and
reports memorisation as accuracy. `scripts/eval_leakage.sh` trains one model
under each protocol and prints both numbers.

---

## Pipeline

```
 video / camera
      │
      ├─ signer-box crop ─ CLAHE (Lab, clip 2.0, 8x8)
      │
      ▼
 MediaPipe:  HandLandmarker (2 hands, 21x3)  +  PoseLandmarker (nose, shoulders, elbows)
      │
      ▼
 encode_frame() ─ 150-D:  [R shape 63 | flag] [L shape 63 | flag]
                          [R wrist 3] [L wrist 3] [pose 15 | flag]
                          coordinates in a shoulder-centred, shoulder-width frame
      │
      ├─ offline:  32 frames resampled across the clip ──► BiGRU + attention ──► gloss
      │
      └─ live:     motion-energy segmenter ──► clip ──► gloss ──► gloss buffer
                                                                      │
                                            local Ollama: ASL gloss ──┘──► English
                                                                      │
                                                                Piper TTS
```

Every stage after MediaPipe runs on the machine: the classifier, the sentence
model (Ollama) and the voice (Piper). Nothing about the signer leaves the box.

---

## Setup

```bash
bash scripts/setup_mac.sh          # deps + local Piper
bash pipelines/mac/run.sh          # demo on http://127.0.0.1:8000
```

Scripts resolve the interpreter themselves (`scripts/_env.sh` picks the first
Python that can import numpy + OpenCV + MediaPipe), so an unactivated shell still
works. Override with `SIGNTALK_PYTHON=/path/to/python`.

## Word path (WLASL)

```bash
bash scripts/load_wlasl.sh                  # one-time: populate the FiftyOne/HF cache
bash scripts/extract_words.sh               # WLASL100 -> data/wlasl100_clips.npz  (~60 min)
GLOSSES=300 bash scripts/extract_words.sh   # WLASL300
bash scripts/train_words.sh                 # -> models/sign_gru.pt + models/metrics.json
bash scripts/eval_leakage.sh                # -> models/leakage_report.json
```

`src/wlasl_index.py` reads labels, video ids and signer boxes directly from the
cached `samples.json`, so training does not need FiftyOne running.

**Dataset scale, stated plainly:** the local mirror holds 11,980 videos over
2,000 glosses — a *median of 6 videos per gloss*. 2,000-way classification is not
reachable from that, which is why WLASL100 (1,120 videos) and WLASL300 (2,828)
are the reported benchmarks. Always state which subset a number came from, next
to chance (1/N), with top-1 **and** top-5.

## Everyday vocabulary (ASL Signs, 50 signs + a reject class)

WLASL100 is a benchmark, not a demo. Its glosses are chosen to be a
representative slice of the dictionary, so a signer sitting in front of the
camera has little reason to sign any of them. The deployed model is instead
trained on the 50 signs someone would actually use to be understood — *drink,
bathroom, help, finish, more* — drawn from the Google ASL Signs corpus, plus
an explicit `unknown` class.

```bash
bash scripts/extract_asl50.sh    # -> data/asl50_clips.npz  (resumable; Kaggle rate-limits)
bash scripts/train_asl50.sh      # -> models/asl50/{sign_gru.pt,metrics.json,report.json}
bash scripts/overnight.sh        # all of the above, unattended, ending in a promotion decision
```

**The split is participant-disjoint, which is stronger than video-disjoint.**
This corpus records the same person signing many different words, so holding
out *videos* would still let the model study every test signer's hands, build,
camera and lighting during training. Held-out *signers* is the protocol that
answers the question the demo actually poses: does this work for someone the
model has never seen? `signer_split()` in `src/build_asl50.py`.

### Results (51 classes, participant-disjoint, chance = 0.0196)

| | |
|---|---|
| top-1 | **0.689** |
| top-5 | **0.913** |
| top-1 without mirror-TTA | 0.679 |
| validation top-1 | 0.730 |

23,494 clips, n_test = 4,534. Source of truth: `models/asl50/metrics.json`.

### The numbers that decide whether the demo works

Accuracy is the wrong headline for a model with a reject class: the reject
class is deliberately the largest one, so a model answering `unknown` to
everything would score well and be useless. `src/eval_daily.py` reports what a
signer actually experiences instead (`models/asl50/report.json`):

| | |
|---|---|
| recall on vocabulary — of the signs I make, how many does it get? | **0.699** |
| top-3 on vocabulary | 0.868 |
| rejection of unknown — of signs it was never taught, how often does it stay quiet? | 0.645 |
| precision when it speaks — when it does say something, is it right? | **0.736** |
| speaks on | 0.769 of inputs |

Precision is the one that decides whether the demo reads as working or as
babbling, because a wrongly spoken word costs the user more than a missed one.

### The confidence threshold belongs to the checkpoint, not to the server

`WORD_CONF_MIN` gates whether a recognised sign reaches the user, and **it does
not transfer between models**. Correct predictions sit at median confidence
0.55 for the WLASL model and 0.905 for this one, so the 0.15 tuned for the
former lets this one speak on signs it was never taught, while the 0.372
calibrated for this one would suppress a fifth of the former's correct answers.
Neither error shows up in any offline accuracy metric.

So the value is no longer a literal. `src/calibrate_conf.py` measures it on the
**validation** split (choosing it on test would be tuning on test) and writes
`conf_calibration.json` next to the checkpoint; `scripts/promote.py` copies the
two together; `backend/app.py` reads the sidecar, falling back to 0.15 and
still honouring a `WORD_CONF_MIN` environment override. Covered by a test.

    thresh 0.15 -> suppresses 0.1% of correct answers
    thresh 0.372 -> suppresses 3%   (chosen: TARGET_SUPPRESSION)
    thresh 0.50 -> suppresses 7.5%

### Promotion is a decision, not a copy

`scripts/promote.py` replaces the live model only if the new one earns it, and
the comparison is protocol-matched on purpose: the incumbent's 0.397 came from
a random split over clips, so scoring the challenger on held-out *signers* and
calling the difference a regression would be comparing an easy exam to a hard
one. The decision therefore uses a clip-split rerun of the same data, while the
artefact promoted is the signer-split model — the one whose training never saw
its own test signers. **Refusing to promote is a real outcome**, not a failure;
shipping a worse model silently is the one thing the script exists to prevent.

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
velocity fix on test; it *is* separated on validation (0.645 → 0.705), which is
the larger split. The temporal-vs-pooled gap (+0.235) is well outside the error.
Source of truth: `models/metrics.json`.

The velocity fix was a train/serve mismatch, not a tuning change: `with_velocity`
differenced the batch axis instead of the time axis, so the movement half of the
input was cross-clip noise during training and identically zero at inference —
on a task where movement is what separates one sign from another.

Leakage measurement (`models/leakage_report.json`), same features, same data:

| protocol | top-1 |
|---|---|
| A — random split over frames (the original protocol) | 0.737 |
| B — video-disjoint, scored per video | 0.493 |

**1.49x inflation** from the split alone. The original pipeline's inflation was
larger still, because it also had 1,992 classes with a median of 6 videos each.

### Live path (replayed WLASL test videos through the WebSocket)

25 held-out videos driven frame-by-frame through MediaPipe -> the browser's
message format -> the motion segmenter -> the model:

| | top-1 | top-3 | produced a prediction | inference |
|---|---|---|---|---|
| live replay | 12/25 (0.48) | 17/25 (0.68) | 25/25 | ~29 ms |

Live top-1 sits below the offline number because the segmenter chooses its own
boundaries rather than being handed the trimmed clip. Two defects found by this
test and fixed: fixed motion thresholds opened a segment on 76% of frames and
closed one on 5% (so a sign was opened and never ended — 1 of 12 videos yielded
anything), and there was no flush on Stop. Thresholds are now adaptive to the
stream's own motion, and `flush()` always returns something to classify.

## Speaking English, not gloss

The recogniser emits ASL **glosses**. ASL is its own language — topic-comment
order, no articles, no copula, no verb inflection, time markers first — so
speaking `YESTERDAY ME STORE GO` through TTS produces telegraphic output. A
local Ollama model composes the gloss buffer into one English sentence, with the
previously spoken sentences as context, before Piper says it:

| glosses | spoken |
|---|---|
| `TOMORROW SCHOOL GO ME` | "I go to school tomorrow." |
| `COOKIE WANT ME` | "I want a cookie." |
| `DEAF ME` | "I am deaf." |
| `HELP NEED` | "I need help." |

It is instructed to add only the grammar English requires and never to introduce
facts that are not in the glosses. If Ollama is not running the glosses are
spoken as-is — degraded, never broken — and `/health` reports which.

```bash
ollama serve                       # any installed instruct model is picked up
OLLAMA_MODEL=llama3.2 bash pipelines/mac/run.sh   # or name one explicitly
```

## Latency

`bash scripts/bench_latency.sh` → `models/latency_report.json`.

| stage | cost |
|---|---|
| MediaPipe in the browser | ~44 ms/frame on the CPU delegate; now requests GPU |
| word inference (CPU, mirror-TTA) | 4.7 ms |
| segmenter close lag | ~2.5 frames (~108 ms) |
| gloss → English (Ollama, warm) | ~0.7 s |

Three findings worth repeating:

* **The GPU is slower here.** At batch 1 over 32 timesteps, a 0.9M-parameter GRU
  is all kernel-launch overhead: 27.4 ms on MPS against 6.7 ms on CPU. Serving
  defaults to CPU; training still picks the accelerator.
* **Ollama has to be pinned in memory.** A cold call spends 61 s loading weights.
  The server warms it in the background at startup and sends `keep_alive`.
* **A sign gets an answer before it ends.** The open segment is classified every
  few frames and shown dimmed as a provisional guess, so the demo responds during
  the sign rather than only after the closing pause.

## Letter path (ASL Alphabet)

```bash
bash scripts/train_letters.sh      # -> models/ensemble.joblib
```

## Tests

```bash
python -m pytest tests -q          # feature-layout, mirror, split-disjointness guards
```

## Jetson AGX Orin

```bash
bash scripts/setup_jetson.sh
bash pipelines/jetson/run_eval.sh  # local camera, CLAHE, latency CSV, aplay + Piper
```

The Jetson evaluation currently runs the letter path; porting it to word mode is
tracked in `prompt.md`.

---

## Repository notes

* `CLAUDE.md` — invariants that must not be broken (feature/inference parity,
  video-disjoint splits, timestamp handling). Read it before touching the
  pipeline.
* `prompt.md` — current state and the prioritised next steps.
* Accuracy figures quoted in earlier drafts of this README and in
  `paper/draft_with_additions.txt` came from the leaky frame-level protocol and
  are not carried forward. `models/metrics.json` is the source of truth.
