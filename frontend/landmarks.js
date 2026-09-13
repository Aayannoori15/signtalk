// Browser half of the landmark pipeline, shared by the demo and the study
// harness.
//
// This exists so there is exactly one place where MediaPipe output is turned
// into the message the server encodes with `encode_frame`. Invariant 2 says
// training and inference must share one feature function; the browser is the
// front of that path, so a second page with its own copy of the hand/pose
// selection would be a silent way to break it -- the study would then measure
// a pipeline the demo does not run.

const CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const HAND_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const POSE_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";

// must match src/holistic.py POSE_KEEP: nose, L/R shoulder, L/R elbow
export const POSE_KEEP = [0, 11, 12, 13, 14];

// Measured in-browser: hands(2) 35.8 ms + pose 25.0 ms = 60.8 ms -> 16 fps.
// Body position changes far more slowly than handshape, so pose runs every
// Nth frame and its last result is reused. ~44 ms -> ~23 fps.
export const POSE_EVERY = 3;

export function flat(points) {
  const out = [];
  for (const p of points) out.push(p.x, p.y, p.z || 0);
  return out;
}

// MediaPipe defaults to the WASM/CPU delegate. On this machine that is hands
// 36 ms + pose 25 ms, which is the single largest cost in the whole pipeline --
// far larger than the 4.7 ms the classifier takes. Ask for the GPU delegate and
// fall back to CPU if the browser cannot give us one, because a failed delegate
// must degrade, not break the demo.
async function makeLandmarker(fileset, Cls, opts) {
  for (const delegate of ["GPU", "CPU"]) {
    try {
      const m = await Cls.createFromOptions(fileset, {
        ...opts,
        baseOptions: { ...opts.baseOptions, delegate },
      });
      return [m, delegate];
    } catch (e) {
      console.warn("[signtalk]", Cls.name, delegate, "delegate failed", e);
    }
  }
  throw new Error(`could not create ${Cls.name} on either delegate`);
}

export async function createTrackers({ HandLandmarker, PoseLandmarker, FilesetResolver }) {
  const fileset = await FilesetResolver.forVisionTasks(CDN);
  const [hands, handDelegate] = await makeLandmarker(fileset, HandLandmarker, {
    baseOptions: { modelAssetPath: HAND_URL },
    numHands: 2, runningMode: "VIDEO",
    minHandDetectionConfidence: 0.3, minTrackingConfidence: 0.3,
  });
  const [pose, poseDelegate] = await makeLandmarker(fileset, PoseLandmarker, {
    baseOptions: { modelAssetPath: POSE_URL },
    numPoses: 1, runningMode: "VIDEO",
  });
  return { hands, pose, handDelegate, poseDelegate };
}

// Both hands and pose, always: roughly half of the glosses are two-handed, and
// location on the body is a phonological contrast (invariant 3).
export function framePayload(handResult, poseResult) {
  let right = null, left = null;
  (handResult.landmarks || []).forEach((lm, i) => {
    const side = handResult.handedness?.[i]?.[0]?.categoryName || "Right";
    if (side === "Left" && !left) left = flat(lm);
    else if (!right) right = flat(lm);
    else if (!left) left = flat(lm);
  });
  let pose = null;
  const pl = poseResult?.landmarks?.[0];
  if (pl) pose = flat(POSE_KEEP.map(i => pl[i]));
  return { right, left, pose };
}
