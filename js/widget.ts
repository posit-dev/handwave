// Type-only: the MediaPipe scripts themselves are loaded at runtime (see
// assets.ts) and expose these APIs as globals on `window`.
import type * as DrawingUtils from "@mediapipe/drawing_utils";
import type * as Hands from "@mediapipe/hands";

import { AssetModel, loadHandsAssets, loadScript } from "./assets";
import {
  ClapEvent,
  ClutchOptions,
  ClutchVisual,
  defaultClutchOptions,
  GestureTracker,
  isWholeHand,
  ReelVisual,
} from "./gestures";

type MediaPipe = typeof DrawingUtils & typeof Hands;

async function loadMediaPipe(model: AssetModel): Promise<MediaPipe> {
  await Promise.all(
    ["hands.js", "drawing_utils.js"].map((name) =>
      loadScript(model, name)
    )
  );
  return window as unknown as MediaPipe;
}

import "./widget.css";

/** Width of the frames hand tracking sees, for each `resolution`. */
const TRACKING_WIDTHS = { low: 640, high: 1280 };

/**
 * Ask the camera for frames that cover `width` x `height` (or `width` wide,
 * if `height` is null) in the sensor's own shape.
 *
 * Asking for the target width and height directly isn't enough: some cameras
 * offer a 4:3 mode that squashes a 16:9 sensor (the OBSBOT Meet 2's 640x480,
 * for one), and the browser will happily pick it. The largest mode a camera
 * offers is the whole sensor, so ask for that shape, big enough to crop the
 * target size out of.
 */
async function requestFrameSize(
  track: MediaStreamTrack,
  width: number,
  height: number | null
): Promise<void> {
  const caps = track.getCapabilities?.();
  const sensorAspect =
    caps?.width?.max && caps?.height?.max ? caps.width.max / caps.height.max : undefined;
  if (!sensorAspect) return;
  // A target narrower than the sensor needs the full target height.
  const w = height && width / height < sensorAspect ? height * sensorAspect : width;
  try {
    await track.applyConstraints({
      width: { ideal: Math.round(w) },
      height: { ideal: Math.round(w / sensorAspect) },
    });
  } catch (err) {
    console.warn("handwave: couldn't set the camera's frame size", err);
  }
  console.info("handwave: camera frames are", track.getSettings());
}

interface Point {
  x: number;
  y: number;
  z: number;
}

/* Specifies attributes defined with traitlets in ../src/handwave/__init__.py */
interface WidgetModel extends AssetModel {
  get(key: "frame_of_reference"): "image" | "world";
  get(key: "max_num_hands"): number;
  get(key: "model_complexity"): number;
  get(key: "min_detection_confidence"): number;
  get(key: "min_tracking_confidence"): number;
  get(key: "precision"): number;
  get(key: "debug"): boolean;
  get(key: "width"): number;
  get(key: "height"): number | null;
  get(key: "resolution"): "low" | "high";
  get(key: "frame_width"): number;
  get(key: "frame_height"): number;
  get(key: "hands_data"): any;
  get(key: "is_tracking"): boolean;
  get(key: "camera_active"): boolean;
  get(key: "pinch_engage_threshold"): number;
  get(key: "pinch_release_threshold"): number;
  get(key: "clutched_hands"): string[];

  set(key: string, value: any): void;
  save_changes(): void;
  on(event: string, callback: (...args: any[]) => void): void;
}

/**
 * These are the raw results returned by the MediaPipe Hands library.
 */
interface HandTrackResults {
  /**
   * Collection of detected/tracked hands, where each hand is represented as a
   * list of 21 hand landmarks and each landmark is composed of x, y and z. x
   * and y are normalized to [0.0, 1.0] by the image width and height
   * respectively. z represents the landmark depth with the depth at the wrist
   * being the origin, and the smaller the value the closer the landmark is to
   * the camera. The magnitude of z uses roughly the same scale as x.
   */
  multiHandLandmarks?: Array<Array<Point>>;

  /**
   * Collection of detected/tracked hands, where each hand is represented as a
   * list of 21 hand landmarks in world coordinates. Each landmark is composed
   * of x, y and z: real-world 3D coordinates in meters with the origin at the
   * hand’s approximate geometric center.
   */
  multiHandWorldLandmarks?: Array<Array<Point>>;

  /**
   * Collection of handedness of the detected/tracked hands (i.e. is it a left
   * or right hand). Each hand is composed of label and score. label is a
   * string of value either "Left" or "Right". score is the estimated
   * probability of the predicted handedness and is always greater than or
   * equal to 0.5 (and the opposite handedness has an estimated probability of
   * 1 - score).
   *
   * Note that handedness is determined assuming the input image is mirrored,
   * i.e., taken with a front-facing/selfie camera with images flipped
   * horizontally. If it is not the case, please swap the handedness output in
   * the application.
   */
  multiHandedness?: Array<{
    index: number;
    label: "Left" | "Right";
    score: number;
  }>;
  image: CanvasImageSource;
}

function render({ model, el }: { model: WidgetModel; el: HTMLElement }) {
  let container = document.createElement("div");
  container.className = "hand-tracking-container";

  let videoEl = document.createElement("video");
  videoEl.style.display = "none";

  let canvasEl = document.createElement("canvas");
  canvasEl.className = "hand-tracking-canvas";
  // Until the first frame arrives and gives the real shape.
  canvasEl.width = model.get("width");
  canvasEl.height = model.get("height") ?? Math.round((model.get("width") * 3) / 4);

  // The frames hand tracking sees: the camera's frames scaled to the
  // tracking width for `resolution`, and center-cropped to the preview's
  // shape if `height` is set. The preview shows these frames scaled to
  // `width`. Cropping before MediaPipe (rather than only in the preview)
  // keeps the landmarks, the preview and the reported frame size in
  // agreement, and means a hand cropped out of the preview can't drive
  // gestures.
  let frameEl = document.createElement("canvas");
  let frameCtx = frameEl.getContext("2d")!;

  /** The tracking frame size to ask the camera for (height null: any). */
  function trackingSize(): { width: number; height: number | null } {
    const width = TRACKING_WIDTHS[model.get("resolution")] ?? TRACKING_WIDTHS.low;
    const previewHeight = model.get("height");
    return {
      width,
      height: previewHeight ? Math.round((width * previewHeight) / model.get("width")) : null,
    };
  }

  /** Draw the current video frame into frameEl; false if there's none yet. */
  function grabFrame(): boolean {
    const vw = videoEl.videoWidth;
    const vh = videoEl.videoHeight;
    if (videoEl.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !vw || !vh) {
      return false;
    }
    const previewWidth = model.get("width");
    const aspect = (model.get("height") ?? (previewWidth * vh) / vw) / previewWidth;
    const width = trackingSize().width;
    const height = Math.round(width * aspect);
    // Assigning a canvas dimension clears it, so only do it on a change.
    const resize = (c: HTMLCanvasElement, w: number, h: number) => {
      if (c.width !== w) c.width = w;
      if (c.height !== h) c.height = h;
    };
    resize(frameEl, width, height);
    resize(canvasEl, previewWidth, Math.round(previewWidth * aspect));
    if (model.get("frame_width") !== width || model.get("frame_height") !== height) {
      model.set("frame_width", width);
      model.set("frame_height", height);
      model.save_changes();
    }
    // The largest centered region of the video with the frame's shape.
    const scale = Math.min(vw / width, vh / height);
    const sw = width * scale;
    const sh = height * scale;
    frameCtx.drawImage(videoEl, (vw - sw) / 2, (vh - sh) / 2, sw, sh, 0, 0, width, height);
    return true;
  }

  let debugInfo = document.createElement("div");
  debugInfo.className = "hand-tracking-debug";
  debugInfo.style.display = model.get("debug") ? "block" : "none";

  container.appendChild(canvasEl);
  container.appendChild(debugInfo);
  el.appendChild(container);
  el.appendChild(videoEl);

  let canvasCtx = canvasEl.getContext("2d")!;

  function clutchOptions(): ClutchOptions {
    return {
      ...defaultClutchOptions,
      engageThreshold: model.get("pinch_engage_threshold"),
      releaseThreshold: model.get("pinch_release_threshold"),
    };
  }
  const tracker = new GestureTracker(
    clutchOptions(),
    model.get("max_num_hands")
  );
  const updateClutchOptions = () => {
    tracker.opts = clutchOptions();
  };
  model.on("change:pinch_engage_threshold", updateClutchOptions);
  model.on("change:pinch_release_threshold", updateClutchOptions);
  model.on("change:max_num_hands", () => {
    tracker.maxHands = model.get("max_num_hands");
  });

  /** The latest clap, while its flash is still showing on the preview. */
  let lastClap: ClapEvent | undefined;
  /** Whether `lastClap` was the first of a double clap (a smaller flash). */
  let lastClapFirst = false;
  /** Reeling feedback for the current frame, if the hands are in position. */
  let reel: ReelVisual | undefined;
  /** The latest reel step, for its flash on the preview. */
  let lastReel: { t: number; direction: number } | undefined;

  /** Whether malformed hands from MediaPipe have been logged already. */
  let loggedMalformedHand = false;

  /**
   * `results` without any malformed hands. MediaPipe sometimes reports a
   * hand with no landmarks (at times on every frame for a while); reading
   * its points threw on every frame.
   */
  function wholeHands(results: HandTrackResults): HandTrackResults {
    const image = results.multiHandLandmarks ?? [];
    const world = results.multiHandWorldLandmarks;
    const keep = image.map(
      (lm, i) => isWholeHand(lm) && (world?.[i] === undefined || isWholeHand(world[i]))
    );
    if (keep.every(Boolean)) return results;
    if (!loggedMalformedHand) {
      loggedMalformedHand = true;
      console.warn(
        "handwave: skipping malformed hands from MediaPipe (logged once)",
        {
          landmarks: image.map((lm) => lm?.length),
          worldLandmarks: world?.map((lm) => lm?.length),
          handedness: JSON.stringify(results.multiHandedness),
        },
        JSON.stringify(image)?.slice(0, 2000)
      );
    }
    const kept = <T>(xs: T[] | undefined) => xs?.filter((_, i) => keep[i]);
    return {
      ...results,
      multiHandLandmarks: kept(results.multiHandLandmarks),
      multiHandWorldLandmarks: kept(results.multiHandWorldLandmarks),
      multiHandedness: kept(results.multiHandedness),
    };
  }

  /** Runs gesture recognition; returns visuals to draw on the preview. */
  function updateGestures(results: HandTrackResults): ClutchVisual[] {
    const hands = (results.multiHandLandmarks ?? []).map((landmarks, i) => ({
      label: flipHand(results.multiHandedness?.[i]?.label ?? "Right"),
      landmarks,
    }));
    // MediaPipe normalizes landmarks by the frame's width and height.
    const aspect = frameEl.height / frameEl.width;
    const { events, visuals, claps, firstClaps, reels, reelVisual } = tracker.update(
      hands,
      performance.now(),
      aspect
    );
    if (events.length > 0) {
      model.send({ type: "handwave:clutch", events });
    }
    if (claps.length > 0) {
      model.send({ type: "handwave:clap", events: claps });
      lastClap = claps[claps.length - 1];
      lastClapFirst = false;
    } else if (firstClaps.length > 0) {
      lastClap = firstClaps[firstClaps.length - 1];
      lastClapFirst = true;
    }
    if (reels.length > 0) {
      model.send({ type: "handwave:reel", events: reels });
      lastReel = { t: reels[reels.length - 1].t, direction: reels[reels.length - 1].direction };
    }
    reel = reelVisual;
    const engaged = tracker.engagedHands();
    if (engaged.join(",") !== model.get("clutched_hands").join(",")) {
      model.set("clutched_hands", engaged);
    }
    return visuals;
  }

  // When MediaPipe returned its results, over the last second, for the
  // debug panel's frame rate.
  let resultTimes: number[] = [];

  /** Results per second from MediaPipe, averaged over the last second. */
  function resultsPerSecond(): number {
    const now = performance.now();
    resultTimes.push(now);
    while (now - resultTimes[0] > 1000) resultTimes.shift();
    const span = now - resultTimes[0];
    return span > 0 ? ((resultTimes.length - 1) * 1000) / span : 0;
  }

  function onResults(raw: HandTrackResults) {
    const fps = resultsPerSecond();
    const results = wholeHands(raw);
    const clutchVisuals = updateGestures(results);

    // Update model with hand data
    const frameOfReference = model.get("frame_of_reference");
    const landmarks =
      frameOfReference === "world"
        ? results.multiHandWorldLandmarks
        : results.multiHandLandmarks;
    if (landmarks && landmarks.length > 0) {
      let precision = model.get("precision");
      let roundedResults: Array<Array<Point>> = JSON.parse(
        JSON.stringify(landmarks, (_key, value) => {
          if (typeof value === "number") {
            return +value.toFixed(precision);
          }
          return value;
        })
      );
      // Turn [[{x, y, z}, ...]] into [{x: [...], y: [...], z: [...]}]
      let columnarResults = roundedResults.map((hand: Array<Point>) => {
        const handColumnar: Record<string, Array<number>> = {
          x: [],
          y: [],
          z: [],
        };
        for (let landmark of hand) {
          handColumnar.x.push(landmark.x);
          handColumnar.y.push(landmark.y);
          handColumnar.z.push(landmark.z);
        }
        return handColumnar;
      });

      model.set("hands_data", columnarResults);
      model.set(
        "handedness",
        results.multiHandedness?.map((hand) => [
          flipHand(hand.label),
          hand.score,
        ])
      );
      model.set("is_tracking", true);

      // update debug info
      if (model.get("debug") && landmarks[0]) {
        let hand = landmarks[0];
        let wrist = hand[0];
        debugInfo.innerHTML = `
			<strong>Hand Detected</strong><br>
			Wrist: <tt>x=${pretty_coord(wrist.x)}, y=${pretty_coord(
          wrist.y
        )}, z=${pretty_coord(wrist.z)}</tt>
		`;
      }
    } else {
      model.set("hands_data", null);
      model.set("is_tracking", false);
      if (model.get("debug")) {
        debugInfo.innerHTML = "<strong>No hand detected</strong>";
      }
    }
    model.save_changes();

    // Always draw the camera feed
    canvasCtx.save();
    canvasCtx.clearRect(0, 0, canvasEl.width, canvasEl.height);

    // flip for selfie view
    canvasCtx.scale(-1, 1);
    canvasCtx.translate(-canvasEl.width, 0);

    canvasCtx.drawImage(results.image, 0, 0, canvasEl.width, canvasEl.height);

    // Only draw hand landmarks if debug is enabled
    for (let landmarks of results.multiHandLandmarks ?? []) {
      mp.drawConnectors(
        canvasCtx,
        landmarks,
        mp.HAND_CONNECTIONS,
        {
          color: "#00FF00",
          lineWidth: 2,
        }
      );
      mp.drawLandmarks(canvasCtx, landmarks, {
        color: "#FFFFFF",
        radius: 2,
      });
    }

    for (const visual of clutchVisuals) {
      drawClutch(canvasCtx, visual, canvasEl.width, canvasEl.height);
    }
    if (reel) {
      const flash =
        lastReel && performance.now() - lastReel.t < CLAP_FLASH_MS
          ? 1 - (performance.now() - lastReel.t) / CLAP_FLASH_MS
          : 0;
      drawReel(canvasCtx, reel, flash, canvasEl.width, canvasEl.height);
    }
    if (lastClap) {
      const age = (performance.now() - lastClap.t) / CLAP_FLASH_MS;
      if (age < 1) {
        drawClap(canvasCtx, lastClap, age, lastClapFirst, canvasEl.width, canvasEl.height);
      } else {
        lastClap = undefined;
      }
    }

    canvasCtx.restore();

    if (model.get("debug") && clutchVisuals.length > 0) {
      debugInfo.innerHTML +=
        "<br>" +
        clutchVisuals
          .map(
            (v) =>
              `${v.hand} pinch: <tt>${v.ratio.toFixed(2)}</tt> ` +
              `fingers: <tt>${v.straightness.toFixed(2)}</tt> ` +
              `reach: <tt>${v.reach.toFixed(2)}</tt> ${v.gesture} ${v.state}`
          )
          .join("<br>");
    }
    if (model.get("debug")) {
      debugInfo.innerHTML = `<tt>${fps.toFixed(0)}</tt> fps<br>` + debugInfo.innerHTML;
    }
  }

  let disposed = false;
  let mp: MediaPipe;
  let stream: MediaStream | undefined;

  async function start() {
    debugInfo.style.display = "block";
    debugInfo.textContent = "Loading hand tracking model…";
    const [mediapipe, locateFile] = await Promise.all([
      loadMediaPipe(model),
      loadHandsAssets(model, model.get("model_complexity")),
    ]);
    mp = mediapipe;
    debugInfo.style.display = model.get("debug") ? "block" : "none";
    debugInfo.textContent = "";
    if (disposed) return;

    const hands = new mp.Hands({ locateFile });

    hands.setOptions({
      maxNumHands: model.get("max_num_hands"),
      modelComplexity: model.get("model_complexity") as 0 | 1,
      minDetectionConfidence: model.get("min_detection_confidence"),
      minTrackingConfidence: model.get("min_tracking_confidence"),
    });

    hands.onResults(onResults);

    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: trackingSize().width } },
    });
    if (disposed) {
      stream.getTracks().forEach((t) => t.stop());
      return;
    }
    const track = stream.getVideoTracks()[0];
    const size = trackingSize();
    await requestFrameSize(track, size.width, size.height);
    videoEl.srcObject = stream;
    videoEl.muted = true;
    videoEl.playsInline = true;
    await videoEl.play();
    // Send each new camera frame, once MediaPipe is done with the last. Only
    // new ones: the display usually repaints faster than the camera
    // delivers (90+ times a second against 30), and detecting the same
    // frame again is wasted CPU and battery. If a send rejects (an error in
    // onResults, say), log it and carry on, so the preview and gestures
    // don't freeze for good.
    const nextFrame = (callback: () => void) => {
      if ("requestVideoFrameCallback" in videoEl) {
        videoEl.requestVideoFrameCallback(callback);
      } else {
        requestAnimationFrame(callback);
      }
    };
    let lastVideoTime = -1;
    const sendFrames = async () => {
      if (disposed) return;
      // Without requestVideoFrameCallback, skip repaints with no new frame.
      if (videoEl.currentTime !== lastVideoTime && grabFrame()) {
        lastVideoTime = videoEl.currentTime;
        await hands.send({ image: frameEl }).catch((err) => console.error("handwave:", err));
      }
      nextFrame(sendFrames);
    };
    nextFrame(sendFrames);
    model.set("camera_active", true);
    model.save_changes();
  }

  start().catch((err) => {
    console.error(err);
    debugInfo.style.display = "block";
    debugInfo.textContent = `Error: ${err?.message ?? err}`;
  });

  model.on("change:debug", () => {
    // Canvas always visible, only debug info is toggled
    debugInfo.style.display = model.get("debug") ? "block" : "none";
  });

  // Frames are cropped and scaled to the new size right away; also ask the
  // camera for a mode that suits it.
  const refitCamera = () => {
    const track = stream?.getVideoTracks()[0];
    if (!track) return;
    const size = trackingSize();
    requestFrameSize(track, size.width, size.height);
  };
  model.on("change:resolution", refitCamera);
  model.on("change:width", refitCamera);
  model.on("change:height", refitCamera);

  return () => {
    disposed = true;
    stream?.getTracks().forEach((t) => t.stop());
    model.set("camera_active", false);
    model.save_changes();
  };
}

function pretty_coord(value: number, precision: number = 3): string {
  const prefix = value >= 0 ? "+" : "";
  const color = value < 0 ? "#FAA" : value == 0 ? "inherit" : "#FFA";
  return `<span style="color: ${color}">${prefix}${value.toFixed(
    precision
  )}</span>`;
}

const CLUTCH_COLORS = {
  idle: "rgba(255, 255, 255, 0.8)",
  engaged: "#00E5FF",
  frozen: "#FFC400",
  suspended: "#FF9100",
};

/**
 * Draws clutch feedback in raw landmark coordinates (the caller has already
 * mirrored the context), at the pinch point (a circle), or the knuckles of a
 * fist (a larger rounded square), finger gun (a diamond) or claw (a knob: a
 * larger circle with a tick). Idle: a ring that fills as the fingers close.
 * Engaged: a solid marker with a tether back to where the gesture started.
 * Frozen (loosening, or first frame back in view): an amber outline.
 * Suspended (hand gone, or the gesture's fingers at the edge): a dashed
 * orange outline where the hand was, kept inside the frame.
 */
function drawClutch(
  ctx: CanvasRenderingContext2D,
  visual: ClutchVisual,
  width: number,
  height: number
) {
  const radius = visual.gesture === "pinch" ? 12 : 16;
  let x = visual.point.x * width;
  let y = visual.point.y * height;
  if (visual.state === "suspended") {
    const inset = radius + 3;
    x = Math.min(width - inset, Math.max(inset, x));
    y = Math.min(height - inset, Math.max(inset, y));
  }
  const color = CLUTCH_COLORS[visual.state];
  ctx.save();
  ctx.lineWidth = 3;
  ctx.strokeStyle = color;
  ctx.fillStyle = color;

  const marker = () => {
    ctx.beginPath();
    if (visual.gesture === "fist") {
      ctx.roundRect(x - radius, y - radius, 2 * radius, 2 * radius, 5);
    } else if (visual.gesture === "gun") {
      ctx.moveTo(x, y - radius);
      ctx.lineTo(x + radius, y);
      ctx.lineTo(x, y + radius);
      ctx.lineTo(x - radius, y);
      ctx.closePath();
    } else if (visual.gesture === "claw") {
      ctx.arc(x, y, radius, 0, 2 * Math.PI);
      ctx.moveTo(x, y);
      ctx.lineTo(x, y - radius);
    } else {
      ctx.arc(x, y, radius, 0, 2 * Math.PI);
    }
  };

  if (visual.state === "suspended") {
    ctx.setLineDash([4, 3]);
    marker();
    ctx.stroke();
  } else if (visual.state === "idle") {
    if (visual.progress > 0) {
      ctx.beginPath();
      ctx.arc(
        x,
        y,
        radius,
        -Math.PI / 2,
        -Math.PI / 2 + visual.progress * 2 * Math.PI
      );
      ctx.stroke();
    }
  } else {
    if (visual.anchor) {
      const ax = visual.anchor.x * width;
      const ay = visual.anchor.y * height;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(x, y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(ax, ay, 3, 0, 2 * Math.PI);
      ctx.fill();
    }
    marker();
    if (visual.state === "engaged") {
      ctx.globalAlpha = 0.6;
      ctx.fill();
      ctx.globalAlpha = 1;
    }
    ctx.stroke();
  }
  ctx.restore();
}

/** How long a clap's flash shows on the preview. */
const CLAP_FLASH_MS = 400;

/**
 * Draws a clap as a ring expanding and fading from where the hands met, in
 * raw landmark coordinates (the caller has already mirrored the context).
 * `age` runs from 0 (just clapped) to 1 (gone). The first clap of a double
 * clap gets a smaller, thinner ring: it registered, but did nothing yet.
 */
function drawClap(
  ctx: CanvasRenderingContext2D,
  clap: ClapEvent,
  age: number,
  first: boolean,
  width: number,
  height: number
) {
  ctx.save();
  ctx.globalAlpha = 1 - age;
  ctx.lineWidth = first ? 2 : 4;
  ctx.strokeStyle = CLUTCH_COLORS.engaged;
  ctx.beginPath();
  ctx.arc(
    (1 - clap.x) * width,
    clap.y * height,
    first ? 10 + 15 * age : 15 + 45 * age,
    0,
    2 * Math.PI
  );
  ctx.stroke();
  ctx.restore();
}

/**
 * Draws reeling feedback around the reeling hand, in raw landmark
 * coordinates (the caller has already mirrored the context): a faint ring,
 * and an arc that fills toward the next step, clockwise (as the user sees
 * it) for forward. `flash` (0 to 1) fills the ring just after a step.
 */
function drawReel(
  ctx: CanvasRenderingContext2D,
  visual: ReelVisual,
  flash: number,
  width: number,
  height: number
) {
  const x = visual.point.x * width;
  const y = visual.point.y * height;
  const radius = 26;
  ctx.save();
  ctx.lineWidth = 4;
  ctx.strokeStyle = CLUTCH_COLORS.idle;
  ctx.globalAlpha = 0.35;
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.strokeStyle = CLUTCH_COLORS.engaged;
  if (flash > 0) {
    ctx.globalAlpha = flash;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.stroke();
  }
  if (visual.progress !== 0) {
    // The context is mirrored, so a counterclockwise arc here is clockwise
    // on screen.
    ctx.globalAlpha = 1;
    ctx.beginPath();
    ctx.arc(
      x,
      y,
      radius,
      -Math.PI / 2,
      -Math.PI / 2 - visual.progress * 2 * Math.PI,
      visual.progress > 0
    );
    ctx.stroke();
  }
  ctx.restore();
}

function flipHand(label: "Left" | "Right"): "Right" | "Left" {
  return label === "Left" ? "Right" : label === "Right" ? "Left" : label;
}

export default { render };
