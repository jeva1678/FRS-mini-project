/**
 * FRS — Browser-Side 128-D Face Embedding Engine (@vladmandic/face-api)
 * Self-hosted models served from /static/models/ (no external CDN dependencies).
 * Keeps existing Python PCA / Eigenfaces Math Lab endpoints untouched.
 */

(function (global) {
  "use strict";

  const MODEL_URL = "/static/models";
  const FACE_API_SCRIPT_URL = "/static/face-api.js";

  const state = {
    status: "idle", // "idle" | "loading" | "ready" | "error"
    label: "Face Engine Idle",
    loaded: false,
    error: null,
    lastRejectionReason: null,
  };

  let loadPromise = null;
  let sharpnessCanvas = null;
  let sharpnessCtx = null;

  function emitStatus(status, label, error = null) {
    state.status = status;
    state.label = label;
    state.loaded = status === "ready";
    state.error = error;

    try {
      document.querySelectorAll("[data-face-engine-status]").forEach((el) => {
        el.textContent = label;
        el.setAttribute("data-engine-state", status);
      });
      global.dispatchEvent(
        new CustomEvent("frs-face-engine-status", {
          detail: { status, label, loaded: state.loaded, error },
        })
      );
    } catch (_) {}
  }

  function ensureFaceApiScript() {
    if (global.faceapi) return Promise.resolve(global.faceapi);
    return new Promise((resolve, reject) => {
      const existing = document.querySelector(`script[src="${FACE_API_SCRIPT_URL}"]`);
      if (existing) {
        existing.addEventListener("load", () =>
          global.faceapi ? resolve(global.faceapi) : reject(new Error("faceapi failed to initialize"))
        );
        existing.addEventListener("error", () =>
          reject(new Error(`Failed to load ${FACE_API_SCRIPT_URL}`))
        );
        return;
      }
      const script = document.createElement("script");
      script.src = FACE_API_SCRIPT_URL;
      script.async = true;
      script.onload = () =>
        global.faceapi ? resolve(global.faceapi) : reject(new Error("faceapi global missing"));
      script.onerror = () => reject(new Error(`Failed to load ${FACE_API_SCRIPT_URL}`));
      document.head.appendChild(script);
    });
  }

  async function ensureLoaded(options = {}) {
    if (state.loaded && global.faceapi) {
      if (typeof options.onStatus === "function") {
        options.onStatus({ status: "ready", label: "Engine Ready" });
      }
      return true;
    }
    if (loadPromise) {
      return loadPromise;
    }

    const notify = (status, label, err = null) => {
      emitStatus(status, label, err);
      if (typeof options.onStatus === "function") {
        options.onStatus({ status, label, error: err });
      }
    };

    notify("loading", "Loading Face Engine...");

    loadPromise = (async () => {
      try {
        const faceapi = await ensureFaceApiScript();
        await Promise.all([
          faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL),
          faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL),
          faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL),
        ]);
        notify("ready", "Engine Ready");
        return true;
      } catch (err) {
        loadPromise = null;
        const msg = err?.message || "Failed to load face recognition models";
        notify("error", "Face Engine Error", msg);
        throw err;
      }
    })();

    return loadPromise;
  }

  function l2Normalize(vec) {
    let sumSq = 0;
    for (let i = 0; i < vec.length; i++) {
      sumSq += vec[i] * vec[i];
    }
    const norm = Math.sqrt(sumSq);
    const out = new Array(vec.length);
    if (norm <= 1e-8) {
      for (let i = 0; i < vec.length; i++) out[i] = 0;
      return out;
    }
    for (let i = 0; i < vec.length; i++) {
      out[i] = vec[i] / norm;
    }
    return out;
  }

  function getInputDimensions(videoOrCanvas) {
    if (!videoOrCanvas) return { width: 0, height: 0 };
    if (videoOrCanvas instanceof HTMLVideoElement) {
      return {
        width: videoOrCanvas.videoWidth || videoOrCanvas.width || 0,
        height: videoOrCanvas.videoHeight || videoOrCanvas.height || 0,
      };
    }
    return {
      width: videoOrCanvas.width || 0,
      height: videoOrCanvas.height || 0,
    };
  }

  function estimateSharpness(videoOrCanvas, box) {
    try {
      if (!sharpnessCanvas) {
        sharpnessCanvas = document.createElement("canvas");
        sharpnessCanvas.width = 64;
        sharpnessCanvas.height = 64;
        sharpnessCtx = sharpnessCanvas.getContext("2d", { willReadFrequently: true });
      }
      if (!sharpnessCtx) return 100;

      const sx = Math.max(0, Math.floor(box.x));
      const sy = Math.max(0, Math.floor(box.y));
      const sw = Math.max(1, Math.floor(box.width));
      const sh = Math.max(1, Math.floor(box.height));

      sharpnessCtx.drawImage(videoOrCanvas, sx, sy, sw, sh, 0, 0, 64, 64);
      const imgData = sharpnessCtx.getImageData(0, 0, 64, 64).data;

      // Compute fast 4-neighbor Laplacian variance on luminance
      const gray = new Float32Array(64 * 64);
      for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
        gray[i] = 0.299 * imgData[p] + 0.587 * imgData[p + 1] + 0.114 * imgData[p + 2];
      }

      let sum = 0;
      let sumSq = 0;
      let count = 0;
      for (let y = 1; y < 63; y++) {
        for (let x = 1; x < 63; x++) {
          const idx = y * 64 + x;
          const lap =
            gray[idx - 1] + gray[idx + 1] + gray[idx - 64] + gray[idx + 64] - 4 * gray[idx];
          sum += lap;
          sumSq += lap * lap;
          count++;
        }
      }
      const mean = sum / count;
      return Math.max(0, sumSq / count - mean * mean);
    } catch (_) {
      return 100;
    }
  }

  function avgPoint(points) {
    let x = 0;
    let y = 0;
    for (let i = 0; i < points.length; i++) {
      x += points[i].x;
      y += points[i].y;
    }
    return { x: x / points.length, y: y / points.length };
  }

  function evaluateFaceQuality(videoOrCanvas, detResult, inputW, inputH) {
    const box = detResult?.detection?.box;
    const score = Number(detResult?.detection?.score || 0);
    if (!box) return { ok: false, reason: "no_box", qualityScore: 0 };

    // 1. Reject tiny faces
    if (box.width < 48 || box.height < 48 || (inputW > 0 && box.width / inputW < 0.08)) {
      return { ok: false, reason: "tiny", qualityScore: 0.1 };
    }

    // 2. Reject heavily tilted or extreme profile faces via 68-point landmarks
    let tiltScore = 1.0;
    const positions = detResult?.landmarks?.positions;
    if (Array.isArray(positions) && positions.length >= 48) {
      const leftEye = avgPoint(positions.slice(36, 42));
      const rightEye = avgPoint(positions.slice(42, 48));
      const noseTip = positions[30];

      const dx = rightEye.x - leftEye.x;
      const dy = rightEye.y - leftEye.y;
      const interOcular = Math.hypot(dx, dy);
      if (interOcular < 12) {
        return { ok: false, reason: "tiny", qualityScore: 0.15 };
      }

      const rollDeg = Math.abs((Math.atan2(dy, dx) * 180) / Math.PI);
      if (rollDeg > 28) {
        return { ok: false, reason: "tilted", qualityScore: 0.2 };
      }

      const eyeMidX = (leftEye.x + rightEye.x) * 0.5;
      const yawRatio = Math.abs(noseTip.x - eyeMidX) / interOcular;
      if (yawRatio > 0.65) {
        return { ok: false, reason: "tilted", qualityScore: 0.25 };
      }

      tiltScore = Math.max(0, 1 - rollDeg / 35) * Math.max(0, 1 - yawRatio / 0.8);
    }

    // 3. Reject blurry frames
    const sharpnessVar = estimateSharpness(videoOrCanvas, box);
    if (sharpnessVar < 14) {
      return { ok: false, reason: "blurry", qualityScore: 0.2 };
    }
    const sharpScore = Math.min(1, sharpnessVar / 180);

    const sizeScore = inputW > 0 ? Math.min(1, (box.width / inputW) / 0.35) : 0.7;
    const qualityScore = Number(
      Math.max(0, Math.min(1, 0.35 * score + 0.3 * tiltScore + 0.2 * sharpScore + 0.15 * sizeScore)).toFixed(3)
    );

    return { ok: true, reason: "ok", qualityScore };
  }

  function getDetectorOptions() {
    return new global.faceapi.TinyFaceDetectorOptions({
      inputSize: 416,
      scoreThreshold: 0.42,
    });
  }

  async function extractAllDescriptors(videoOrCanvas, options = {}) {
    await ensureLoaded(options);
    const { width: inputW, height: inputH } = getInputDimensions(videoOrCanvas);
    if (inputW <= 0 || inputH <= 0) return [];

    const detections = await global.faceapi
      .detectAllFaces(videoOrCanvas, getDetectorOptions())
      .withFaceLandmarks()
      .withFaceDescriptors();

    if (!Array.isArray(detections) || detections.length === 0) {
      state.lastRejectionReason = "no_face";
      return [];
    }

    // Sort largest face first so index 0 is always the closest/primary face
    const sorted = [...detections].sort((a, b) => {
      const areaA = a.detection.box.width * a.detection.box.height;
      const areaB = b.detection.box.width * b.detection.box.height;
      return areaB - areaA;
    });

    const validFaces = [];
    for (const det of sorted) {
      if (!det.descriptor || det.descriptor.length !== 128) continue;
      const q = evaluateFaceQuality(videoOrCanvas, det, inputW, inputH);
      if (!q.ok) {
        state.lastRejectionReason = q.reason;
        continue;
      }
      const b = det.detection.box;
      validFaces.push({
        descriptor: l2Normalize(det.descriptor),
        box: {
          x: Math.round(b.x),
          y: Math.round(b.y),
          width: Math.round(b.width),
          height: Math.round(b.height),
        },
        qualityScore: q.qualityScore,
        score: Number((det.detection.score || 0).toFixed(3)),
      });
    }

    if (validFaces.length > 0) {
      state.lastRejectionReason = null;
    }
    return validFaces;
  }

  async function extractDescriptor(videoOrCanvas, options = {}) {
    const all = await extractAllDescriptors(videoOrCanvas, options);
    return all.length > 0 ? all[0] : null;
  }

  function euclideanDistance(a, b) {
    if (!a || !b || a.length !== b.length) return Infinity;
    let sum = 0;
    for (let i = 0; i < a.length; i++) {
      const diff = a[i] - b[i];
      sum += diff * diff;
    }
    return Math.sqrt(sum);
  }

  function cosineSimilarity(a, b) {
    if (!a || !b || a.length !== b.length) return 0;
    let dot = 0;
    let na = 0;
    let nb = 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
      na += a[i] * a[i];
      nb += b[i] * b[i];
    }
    const denom = Math.sqrt(na) * Math.sqrt(nb);
    return denom > 1e-8 ? dot / denom : 0;
  }

  global.frsFaceEngine = {
    MODEL_URL,
    ensureLoaded,
    getStatus: () => ({ ...state }),
    extractDescriptor,
    extractAllDescriptors,
    l2Normalize,
    euclideanDistance,
    cosineSimilarity,
  };
})(window);
