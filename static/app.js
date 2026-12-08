import { FilesetResolver, FaceLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

// Canonical 468-point Face Mesh indices matching Python drowsiness_detector/config.py
const LEFT_EYE = [362, 385, 387, 263, 373, 380];
const RIGHT_EYE = [33, 160, 158, 133, 153, 144];
const MOUTH_CONTOUR = [78, 82, 13, 312, 308, 317, 14, 87];
const MOUTH_PAIRS = [
  [82, 87],
  [13, 14],
  [312, 317],
];

const PRESETS = {
  standard: { ear: 0.23, earFrames: 18, mar: 0.55, marFrames: 12 },
  strict: { ear: 0.25, earFrames: 12, mar: 0.50, marFrames: 8 },
  relaxed: { ear: 0.20, earFrames: 24, mar: 0.62, marFrames: 16 },
};

const state = {
  earThreshold: 0.23,
  earFrames: 18,
  marThreshold: 0.55,
  marFrames: 12,
  muted: false,
  mirror: true,
  showMesh: true,
  streaming: false,
  stream: null,
  rafId: null,
  faceLandmarker: null,
  engineMode: "loading", // "gpu" | "cpu" | "ws"
  ws: null,
  awaitingWs: false,
  lastWsSent: 0,
  drowsyFrames: 0,
  yawnFrames: 0,
  drowsyEvents: 0,
  yawnEvents: 0,
  drowsyActive: false,
  yawnActive: false,
  fps: 0,
  lastFrameTs: 0,
  lastChartTs: 0,
  lastVideoTime: -1,
  lastSoundTs: 0,
  audioCtx: null,
  calibrating: false,
  calibrationSamples: [],
  history: [],
  logsCache: [],
  logFilter: "ALL",
};

const $ = (id) => document.getElementById(id);

// ---------- Audio (Web Audio API) ----------
function ensureAudioContext() {
  if (!state.audioCtx) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (Ctx) state.audioCtx = new Ctx();
  }
  if (state.audioCtx && state.audioCtx.state === "suspended") {
    state.audioCtx.resume().catch(() => {});
  }
}

function playAlertTone(kind) {
  if (state.muted) return;
  const now = performance.now();
  if (now - state.lastSoundTs < 2400) return;
  state.lastSoundTs = now;

  ensureAudioContext();
  if (!state.audioCtx) return;

  const ctx = state.audioCtx;
  const beep = (freq, offset, dur) => {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.value = freq;
    const t0 = ctx.currentTime + offset;
    gain.gain.setValueAtTime(0.001, t0);
    gain.gain.exponentialRampToValueAtTime(0.22, t0 + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.001, t0 + dur);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(t0);
    osc.stop(t0 + dur + 0.02);
  };

  if (kind === "DROWSY") {
    beep(880, 0, 0.14);
    beep(880, 0.2, 0.14);
  } else {
    beep(587.33, 0, 0.22);
  }
}

// ---------- Geometry Metrics (Matches Python metrics.py) ----------
function dist2d(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function toPixelPt(lm, width, height, mirror) {
  return {
    x: (mirror ? 1 - lm.x : lm.x) * width,
    y: lm.y * height,
  };
}

function computeEAR(landmarks, indices, width, height, mirror) {
  const pts = indices.map((i) => toPixelPt(landmarks[i], width, height, mirror));
  const v1 = dist2d(pts[1], pts[5]);
  const v2 = dist2d(pts[2], pts[4]);
  const h = dist2d(pts[0], pts[3]);
  const ear = h > 1e-6 ? (v1 + v2) / (2.0 * h) : 0;
  return { ear, pts };
}

function computeMAR(landmarks, width, height, mirror) {
  const cLeft = toPixelPt(landmarks[78], width, height, mirror);
  const cRight = toPixelPt(landmarks[308], width, height, mirror);
  const horiz = dist2d(cLeft, cRight);
  let vertSum = 0;
  for (const [u, l] of MOUTH_PAIRS) {
    vertSum += dist2d(
      toPixelPt(landmarks[u], width, height, mirror),
      toPixelPt(landmarks[l], width, height, mirror)
    );
  }
  const mar = horiz > 1e-6 ? vertSum / (MOUTH_PAIRS.length * horiz) : 0;
  const pts = MOUTH_CONTOUR.map((i) => toPixelPt(landmarks[i], width, height, mirror));
  return { mar, pts };
}

// ---------- Browser FaceLandmarker Loader ----------
function setEnginePill(cls, text) {
  const pill = $("engine-badge");
  pill.className = `status-pill ${cls}`;
  $("engine-text").textContent = text;
}

async function initFaceLandmarker() {
  try {
    const resolver = await FilesetResolver.forVisionTasks(WASM_URL);
    try {
      state.faceLandmarker = await FaceLandmarker.createFromOptions(resolver, {
        baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
        runningMode: "VIDEO",
        numFaces: 1,
        minFaceDetectionConfidence: 0.5,
        minFacePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      state.engineMode = "gpu";
      setEnginePill("live", "GPU Ready");
    } catch (_) {
      state.faceLandmarker = await FaceLandmarker.createFromOptions(resolver, {
        baseOptions: { modelAssetPath: MODEL_URL, delegate: "CPU" },
        runningMode: "VIDEO",
        numFaces: 1,
      });
      state.engineMode = "cpu";
      setEnginePill("live", "WASM Ready");
    }
  } catch (_) {
    state.engineMode = "ws";
    setEnginePill("idle", "Server Fallback");
  }
}

// ---------- Navigation, Theme & Settings ----------
document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.view;
    document.querySelectorAll(".nav-tab").forEach((b) => {
      b.classList.toggle("active", b === btn);
      b.setAttribute("aria-selected", b === btn ? "true" : "false");
    });
    document.querySelectorAll(".view").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `view-${target}`);
    });
    if (target === "logs") loadLogs();
  });
});

$("theme-btn").addEventListener("click", () => {
  const html = document.documentElement;
  html.dataset.theme = html.dataset.theme === "dark" ? "light" : "dark";
  drawChart($("live-chart-canvas"), state.history);
});

$("mute-btn").addEventListener("click", () => {
  state.muted = !state.muted;
  $("icon-sound-on").classList.toggle("hidden", state.muted);
  $("icon-sound-off").classList.toggle("hidden", !state.muted);
  $("mute-label").textContent = state.muted ? "Muted" : "Audio On";
});

const toggleDrawer = (open) => {
  $("settings-drawer").classList.toggle("hidden", !open);
  $("drawer-backdrop").classList.toggle("hidden", !open);
};
$("open-settings-btn").addEventListener("click", () => toggleDrawer(true));
$("close-settings-btn").addEventListener("click", () => toggleDrawer(false));
$("drawer-backdrop").addEventListener("click", () => toggleDrawer(false));

function syncSettingsUI() {
  $("ear-thresh").value = state.earThreshold;
  $("ear-thresh-val").textContent = state.earThreshold.toFixed(2);
  $("ear-thresh-label").textContent = state.earThreshold.toFixed(2);
  $("ear-marker").style.left = `${Math.min(100, (state.earThreshold / 0.45) * 100)}%`;

  $("ear-frames").value = state.earFrames;
  $("ear-frames-val").textContent = String(state.earFrames);

  $("mar-thresh").value = state.marThreshold;
  $("mar-thresh-val").textContent = state.marThreshold.toFixed(2);
  $("mar-thresh-label").textContent = state.marThreshold.toFixed(2);
  $("mar-marker").style.left = `${Math.min(100, state.marThreshold * 100)}%`;

  $("mar-frames").value = state.marFrames;
  $("mar-frames-val").textContent = String(state.marFrames);

  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(
      JSON.stringify({
        type: "config",
        ear_threshold: state.earThreshold,
        mar_threshold: state.marThreshold,
        ear_frames: state.earFrames,
        mar_frames: state.marFrames,
      })
    );
  }
  drawChart($("live-chart-canvas"), state.history);
}

$("preset-select").addEventListener("change", (e) => {
  const p = PRESETS[e.target.value];
  if (!p) return;
  state.earThreshold = p.ear;
  state.earFrames = p.earFrames;
  state.marThreshold = p.mar;
  state.marFrames = p.marFrames;
  syncSettingsUI();
});

["ear-thresh", "ear-frames", "mar-thresh", "mar-frames"].forEach((id) => {
  $(id).addEventListener("input", () => {
    state.earThreshold = parseFloat($("ear-thresh").value);
    state.earFrames = parseInt($("ear-frames").value, 10);
    state.marThreshold = parseFloat($("mar-thresh").value);
    state.marFrames = parseInt($("mar-frames").value, 10);
    syncSettingsUI();
  });
});

$("mirror-toggle").addEventListener("change", () => {
  state.mirror = $("mirror-toggle").checked;
});
$("mesh-toggle").addEventListener("change", () => {
  state.showMesh = $("mesh-toggle").checked;
});

// ---------- Backend Event Logging ----------
async function logClientEvent(eventType, ear, mar, status, details = "") {
  try {
    await fetch("/api/events", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        source: `webcam:${state.engineMode}`,
        event_type: eventType,
        ear: Number(ear.toFixed(4)),
        mar: Number(mar.toFixed(4)),
        status,
        details,
      }),
    });
  } catch (_) {}
}

// ---------- Webcam & Synchronized Render Loop ----------
async function populateCameras() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter((d) => d.kind === "videoinput");
    const sel = $("camera-select");
    sel.innerHTML = "";
    if (cams.length === 0) {
      sel.innerHTML = '<option value="">Default Camera</option>';
      return;
    }
    cams.forEach((cam, idx) => {
      const opt = document.createElement("option");
      opt.value = cam.deviceId;
      opt.textContent = cam.label || `Camera ${idx + 1}`;
      sel.appendChild(opt);
    });
  } catch (_) {}
}

function setFeedback(text, isError = false) {
  const el = $("cam-feedback");
  el.textContent = text;
  el.classList.toggle("error", isError);
}

async function startWebcam() {
  ensureAudioContext();
  setFeedback("");

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setFeedback("Camera access requires HTTPS or localhost.", true);
    return;
  }

  const deviceId = $("camera-select").value;
  const constraints = {
    video: {
      width: { ideal: 640 },
      height: { ideal: 480 },
      frameRate: { ideal: 30, max: 60 },
      ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
    },
    audio: false,
  };

  try {
    state.stream = await navigator.mediaDevices.getUserMedia(constraints);
  } catch (err) {
    setFeedback(`Camera error: ${err.message}`, true);
    return;
  }

  await populateCameras();
  const video = $("webcam-video");
  video.srcObject = state.stream;
  await video.play();

  $("cam-placeholder").classList.add("hidden");
  $("hud-fps").classList.remove("hidden");
  $("hud-mode").classList.remove("hidden");
  $("hud-mode").textContent = state.engineMode.toUpperCase();
  $("snapshot-btn").disabled = false;
  $("calibrate-btn").disabled = false;
  $("toggle-cam-btn").textContent = "Stop Webcam";
  setEnginePill("live", `Active · ${state.engineMode.toUpperCase()}`);

  state.streaming = true;
  state.lastFrameTs = performance.now();
  state.lastVideoTime = -1;

  if (state.engineMode === "ws") {
    connectWebSocketFallback();
  }
  state.rafId = requestAnimationFrame(renderLoop);
}

function stopWebcam() {
  state.streaming = false;
  state.calibrating = false;
  if (state.rafId) cancelAnimationFrame(state.rafId);
  if (state.ws) {
    state.ws.close();
    state.ws = null;
  }
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }

  const video = $("webcam-video");
  video.srcObject = null;

  const canvas = $("stage-canvas");
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);

  $("cam-placeholder").classList.remove("hidden");
  $("hud-fps").classList.add("hidden");
  $("hud-mode").classList.add("hidden");
  $("hud-alert-banner").classList.add("hidden");
  $("alert-vignette").classList.add("hidden");
  $("video-stage").classList.remove("alert-drowsy", "alert-yawning");
  $("snapshot-btn").disabled = true;
  $("calibrate-btn").disabled = true;
  $("toggle-cam-btn").textContent = "Start Webcam";
  setEnginePill(state.faceLandmarker ? "live" : "idle", state.faceLandmarker ? `${state.engineMode.toUpperCase()} Ready` : "Server Fallback");
  resetTelemetryUI();
}

function drawPolygon(ctx, pts, color) {
  if (!pts || pts.length === 0) return;
  ctx.beginPath();
  pts.forEach((p, i) => {
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  });
  ctx.closePath();
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.fillStyle = color;
  for (const p of pts) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, 2.2, 0, Math.PI * 2);
    ctx.fill();
  }
}

function renderLoop(now) {
  if (!state.streaming) return;
  state.rafId = requestAnimationFrame(renderLoop);

  const video = $("webcam-video");
  if (video.readyState < 2 || video.videoWidth === 0) return;

  const canvas = $("stage-canvas");
  if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
  }
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;

  // Draw the video frame synchronously onto the unified canvas
  ctx.save();
  if (state.mirror) {
    ctx.translate(w, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(video, 0, 0, w, h);
  ctx.restore();

  // Only run inference when a new camera frame has arrived
  if (video.currentTime === state.lastVideoTime) return;
  state.lastVideoTime = video.currentTime;

  const dt = now - state.lastFrameTs;
  state.lastFrameTs = now;
  if (dt > 0) {
    const instFps = 1000 / dt;
    state.fps = state.fps > 0 ? state.fps * 0.85 + instFps * 0.15 : instFps;
  }

  if (state.faceLandmarker) {
    const results = state.faceLandmarker.detectForVideo(video, now);
    const lms = results.faceLandmarks && results.faceLandmarks[0];

    if (!lms) {
      state.drowsyFrames = 0;
      state.yawnFrames = 0;
      state.drowsyActive = false;
      state.yawnActive = false;
      applyTelemetry({
        faceDetected: false,
        ear: 0,
        leftEar: 0,
        rightEar: 0,
        mar: 0,
        isDrowsy: false,
        isYawning: false,
        status: "NO FACE",
      });
      return;
    }

    const left = computeEAR(lms, LEFT_EYE, w, h, state.mirror);
    const right = computeEAR(lms, RIGHT_EYE, w, h, state.mirror);
    const avgEar = (left.ear + right.ear) / 2.0;
    const mouth = computeMAR(lms, w, h, state.mirror);

    // Personal baseline calibration if active
    if (state.calibrating) {
      state.calibrationSamples.push(avgEar);
      if (state.calibrationSamples.length >= 30) {
        const sorted = [...state.calibrationSamples].sort((a, b) => a - b);
        const median = sorted[Math.floor(sorted.length / 2)];
        state.earThreshold = Math.min(0.30, Math.max(0.16, Number((median * 0.76).toFixed(2))));
        state.calibrating = false;
        state.calibrationSamples = [];
        syncSettingsUI();
        setFeedback(`Calibrated EAR threshold to ${state.earThreshold.toFixed(2)} (baseline ${median.toFixed(3)})`);
      }
    }

    // Temporal streak state machine
    if (avgEar < state.earThreshold) {
      state.drowsyFrames += 1;
    } else {
      state.drowsyFrames = 0;
      state.drowsyActive = false;
    }
    const isDrowsy = state.drowsyFrames >= state.earFrames;
    if (isDrowsy && !state.drowsyActive) {
      state.drowsyActive = true;
      state.drowsyEvents += 1;
      logClientEvent("DROWSY_DETECTED", avgEar, mouth.mar, isDrowsy ? "DROWSY" : "ALERT", `streak=${state.drowsyFrames}`);
    }

    if (mouth.mar > state.marThreshold) {
      state.yawnFrames += 1;
    } else {
      state.yawnFrames = 0;
      state.yawnActive = false;
    }
    const isYawning = state.yawnFrames >= state.marFrames;
    if (isYawning && !state.yawnActive) {
      state.yawnActive = true;
      state.yawnEvents += 1;
      logClientEvent("YAWNING_DETECTED", avgEar, mouth.mar, "YAWNING", `streak=${state.yawnFrames}`);
    }

    if (state.showMesh) {
      const eyeCol = isDrowsy ? "#ef4444" : "#10b981";
      const mouthCol = isYawning ? "#f59e0b" : "#38bdf8";
      drawPolygon(ctx, left.pts, eyeCol);
      drawPolygon(ctx, right.pts, eyeCol);
      drawPolygon(ctx, mouth.pts, mouthCol);
    }

    applyTelemetry({
      faceDetected: true,
      ear: avgEar,
      leftEar: left.ear,
      rightEar: right.ear,
      mar: mouth.mar,
      isDrowsy,
      isYawning,
      status: isDrowsy && isYawning ? "DROWSY + YAWNING" : isDrowsy ? "DROWSY" : isYawning ? "YAWNING" : "ALERT",
    });
  } else if (state.ws && state.ws.readyState === WebSocket.OPEN && !state.awaitingWs && now - state.lastWsSent > 90) {
    state.lastWsSent = now;
    state.awaitingWs = true;
    canvas.toBlob(
      (blob) => {
        if (blob && state.ws && state.ws.readyState === WebSocket.OPEN) state.ws.send(blob);
        else state.awaitingWs = false;
      },
      "image/jpeg",
      0.7
    );
  }
}

function connectWebSocketFallback() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  state.ws = new WebSocket(`${proto}//${location.host}/ws/detect`);
  state.ws.onopen = () => syncSettingsUI();
  state.ws.onmessage = (event) => {
    state.awaitingWs = false;
    const d = JSON.parse(event.data);
    if (d.type === "telemetry") {
      state.drowsyFrames = d.drowsy_frames;
      state.yawnFrames = d.yawn_frames;
      state.drowsyEvents = d.drowsy_events;
      state.yawnEvents = d.yawn_events;
      applyTelemetry({
        faceDetected: d.face_detected,
        ear: d.ear,
        leftEar: d.left_ear,
        rightEar: d.right_ear,
        mar: d.mar,
        isDrowsy: d.is_drowsy,
        isYawning: d.is_yawning,
        status: d.status,
      });
    }
  };
}

function applyTelemetry(data) {
  $("hud-fps").textContent = `${Math.round(state.fps)} FPS`;

  const stage = $("video-stage");
  const banner = $("hud-alert-banner");
  const statusCard = $("status-card");
  const vignette = $("alert-vignette");

  stage.classList.remove("alert-drowsy", "alert-yawning");
  statusCard.classList.remove("state-idle", "state-ok", "state-warn", "state-danger");
  banner.classList.add("hidden");
  banner.classList.remove("yawn");
  vignette.classList.add("hidden");

  if (!data.faceDetected) {
    statusCard.classList.add("state-idle");
    $("status-title").textContent = "No Face Detected";
    $("status-desc").textContent = "Center driver face in good lighting.";
    setEnginePill("live", "Scanning");
  } else if (data.isDrowsy) {
    stage.classList.add("alert-drowsy");
    statusCard.classList.add("state-danger");
    $("status-title").textContent = data.isYawning ? "Drowsiness & Yawning" : "Drowsiness Alert";
    $("status-desc").textContent = "Sustained eye closure below EAR threshold!";
    banner.textContent = "WAKE UP · DROWSINESS DETECTED";
    banner.classList.remove("hidden");
    vignette.classList.remove("hidden");
    setEnginePill("alert", "Alert");
    playAlertTone("DROWSY");
  } else if (data.isYawning) {
    stage.classList.add("alert-yawning");
    statusCard.classList.add("state-warn");
    $("status-title").textContent = "Yawning Detected";
    $("status-desc").textContent = "Wide mouth opening detected.";
    banner.textContent = "FATIGUE WARNING · YAWNING";
    banner.classList.remove("hidden");
    banner.classList.add("yawn");
    setEnginePill("alert", "Yawning");
    playAlertTone("YAWNING");
  } else {
    statusCard.classList.add("state-ok");
    $("status-title").textContent = "Driver Attentive";
    $("status-desc").textContent = "Eye & mouth metrics within safe range.";
    setEnginePill("live", `Monitoring · ${Math.round(state.fps)} FPS`);
  }

  $("streak-text").textContent = `${state.drowsyFrames} / ${state.earFrames}`;
  $("streak-fill").style.width = `${Math.min(100, (state.drowsyFrames / Math.max(1, state.earFrames)) * 100)}%`;

  $("ear-value").textContent = data.ear.toFixed(3);
  $("left-ear-val").textContent = data.leftEar.toFixed(3);
  $("right-ear-val").textContent = data.rightEar.toFixed(3);
  $("mar-value").textContent = data.mar.toFixed(3);
  $("yawn-streak-val").textContent = String(state.yawnFrames);
  $("drowsy-count-val").textContent = String(state.drowsyEvents);
  $("yawn-count-val").textContent = String(state.yawnEvents);

  $("ear-fill").style.width = `${Math.min(100, Math.max(0, (data.ear / 0.45) * 100))}%`;
  const eyeClosed = data.faceDetected && data.ear < state.earThreshold;
  $("ear-fill").style.background = !data.faceDetected ? "#64748b" : eyeClosed ? "var(--danger)" : "var(--ok)";
  $("ear-badge").className = `badge ${!data.faceDetected ? "badge-muted" : eyeClosed ? "badge-danger" : "badge-ok"}`;
  $("ear-badge").textContent = !data.faceDetected ? "No Face" : eyeClosed ? "Closed" : "Open";

  $("mar-fill").style.width = `${Math.min(100, Math.max(0, data.mar * 100))}%`;
  const mouthOpen = data.faceDetected && data.mar > state.marThreshold;
  $("mar-fill").style.background = !data.faceDetected ? "#64748b" : mouthOpen ? "var(--warn)" : "var(--accent)";
  $("mar-badge").className = `badge ${!data.faceDetected ? "badge-muted" : mouthOpen ? "badge-warn" : "badge-ok"}`;
  $("mar-badge").textContent = !data.faceDetected ? "No Face" : mouthOpen ? "Yawning" : "Normal";

  const nowTs = performance.now();
  if (state.history.length === 0 || nowTs - state.lastChartTs >= 150) {
    state.lastChartTs = nowTs;
    state.history.push({ ear: data.ear, mar: data.mar });
    if (state.history.length > 75) state.history.shift();
    drawChart($("live-chart-canvas"), state.history);
  }
}

function resetTelemetryUI() {
  $("status-card").className = "card status-card state-idle";
  $("status-title").textContent = "Camera Idle";
  $("status-desc").textContent = "Start webcam or test photos in Image Demo.";
  $("streak-text").textContent = `0 / ${state.earFrames}`;
  $("streak-fill").style.width = "0%";
  $("ear-value").textContent = "0.000";
  $("left-ear-val").textContent = "0.000";
  $("right-ear-val").textContent = "0.000";
  $("mar-value").textContent = "0.000";
  $("ear-fill").style.width = "0%";
  $("mar-fill").style.width = "0%";
  $("ear-badge").className = "badge badge-muted";
  $("ear-badge").textContent = "Idle";
  $("mar-badge").className = "badge badge-muted";
  $("mar-badge").textContent = "Idle";
}

$("toggle-cam-btn").addEventListener("click", () => {
  if (state.streaming) stopWebcam();
  else startWebcam();
});
$("placeholder-start-btn").addEventListener("click", startWebcam);

$("calibrate-btn").addEventListener("click", () => {
  if (!state.streaming) return;
  state.calibrating = true;
  state.calibrationSamples = [];
  setFeedback("Keep eyes open naturally for ~1 second to calibrate...");
});

$("reset-counters-btn").addEventListener("click", () => {
  state.drowsyFrames = 0;
  state.yawnFrames = 0;
  state.drowsyEvents = 0;
  state.yawnEvents = 0;
  state.drowsyActive = false;
  state.yawnActive = false;
  state.history = [];
  drawChart($("live-chart-canvas"), state.history);
  $("drowsy-count-val").textContent = "0";
  $("yawn-count-val").textContent = "0";
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify({ type: "reset" }));
  }
});

$("snapshot-btn").addEventListener("click", () => {
  const canvas = $("stage-canvas");
  if (!canvas.width) return;
  canvas.toBlob(async (blob) => {
    if (!blob) return;
    const fd = new FormData();
    fd.append("file", blob, "webcam_snapshot.jpg");
    fd.append("ear_threshold", String(state.earThreshold));
    fd.append("mar_threshold", String(state.marThreshold));
    const res = await fetch("/api/analyze-image", { method: "POST", body: fd });
    const data = await res.json();
    $("live-snapshot-wrap").classList.remove("hidden");
    $("live-snapshot-dl").href = data.annotated_image;
    $("live-snapshot-grid").innerHTML = renderImageCompareHTML(data);
  }, "image/jpeg", 0.92);
});

// ---------- Smooth Gradient Area Chart ----------
function drawChart(canvas, points) {
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 320;
  const height = parseInt(canvas.getAttribute("height"), 10) || 126;
  canvas.width = width * dpr;
  canvas.height = height * dpr;

  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);

  const styles = getComputedStyle(document.documentElement);
  const borderCol = styles.getPropertyValue("--border").trim() || "rgba(255,255,255,0.08)";
  const okCol = styles.getPropertyValue("--ok").trim() || "#10b981";
  const accentCol = styles.getPropertyValue("--accent").trim() || "#38bdf8";
  const dangerCol = styles.getPropertyValue("--danger").trim() || "#ef4444";
  const warnCol = styles.getPropertyValue("--warn").trim() || "#f59e0b";

  const pad = 8;
  const w = width - pad * 2;
  const h = height - pad * 2;

  ctx.strokeStyle = borderCol;
  ctx.lineWidth = 1;
  [0.25, 0.5, 0.75].forEach((frac) => {
    const y = pad + h * (1 - frac);
    ctx.beginPath();
    ctx.moveTo(pad, y);
    ctx.lineTo(pad + w, y);
    ctx.stroke();
  });

  const drawRule = (val, color) => {
    const y = pad + h * (1 - Math.min(1, Math.max(0, val)));
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.moveTo(pad, y);
    ctx.lineTo(pad + w, y);
    ctx.stroke();
    ctx.restore();
  };
  drawRule(state.earThreshold, dangerCol);
  drawRule(state.marThreshold, warnCol);

  if (!points || points.length < 2) return;

  const drawSeries = (key, color) => {
    ctx.beginPath();
    points.forEach((pt, idx) => {
      const x = pad + (idx / Math.max(1, points.length - 1)) * w;
      const y = pad + h * (1 - Math.min(1, Math.max(0, pt[key])));
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.stroke();

    // Soft area fill
    ctx.lineTo(pad + w, pad + h);
    ctx.lineTo(pad, pad + h);
    ctx.closePath();
    const grad = ctx.createLinearGradient(0, pad, 0, pad + h);
    grad.addColorStop(0, color === okCol ? "rgba(16,185,129,0.18)" : "rgba(56,189,248,0.18)");
    grad.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = grad;
    ctx.fill();
  };

  drawSeries("ear", okCol);
  drawSeries("mar", accentCol);
}

// ---------- Image Demo ----------
function renderImageCompareHTML(data) {
  const statusBadge = !data.face_detected
    ? '<span class="badge badge-muted">No Face</span>'
    : data.is_drowsy
    ? `<span class="badge badge-danger">${data.status}</span>`
    : data.is_yawning
    ? `<span class="badge badge-warn">${data.status}</span>`
    : '<span class="badge badge-ok">ALERT</span>';

  return `
    <div class="img-box">
      <img src="${data.original_image}" alt="Original input" />
      <div class="img-caption">Original Input</div>
    </div>
    <div class="img-box">
      <img src="${data.annotated_image}" alt="Annotated result" />
      <div class="img-caption">Face Mesh Telemetry</div>
    </div>
    <div class="card" style="padding:1rem;">
      <div class="metric-top">
        <span class="card-eyebrow">Detection Result</span>
        ${statusBadge}
      </div>
      <div style="margin:0.75rem 0;">
        <div class="card-eyebrow">Avg EAR (L / R)</div>
        <div class="mono-md">${data.ear.toFixed(3)}</div>
        <div class="eye-split">${data.left_ear.toFixed(3)} / ${data.right_ear.toFixed(3)}</div>
      </div>
      <div style="margin:0.75rem 0 1rem;">
        <div class="card-eyebrow">Mouth MAR</div>
        <div class="mono-md">${data.mar.toFixed(3)}</div>
      </div>
      <a class="btn btn-primary" style="width:100%;" href="${data.annotated_image}" download="annotated_${data.filename}.png">Download PNG</a>
    </div>
  `;
}

async function handleImageFiles(files) {
  if (!files || files.length === 0) return;
  ensureAudioContext();
  const list = $("image-results-list");
  list.innerHTML = "";

  for (const file of files) {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("ear_threshold", String(state.earThreshold));
    fd.append("mar_threshold", String(state.marThreshold));

    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `<div class="card-head"><h3>${file.name}</h3></div><p class="subtitle">Analyzing...</p>`;
    list.appendChild(card);

    try {
      const res = await fetch("/api/analyze-image", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed");

      if (data.is_drowsy) playAlertTone("DROWSY");
      else if (data.is_yawning) playAlertTone("YAWNING");

      card.innerHTML = `
        <div class="card-head"><h3>${data.filename}</h3></div>
        <div class="compare-grid">${renderImageCompareHTML(data)}</div>
      `;
    } catch (err) {
      card.innerHTML = `<div class="card-head"><h3>${file.name}</h3></div><p class="feedback-text error">${err.message}</p>`;
    }
  }
}

$("image-file-input").addEventListener("change", (e) => handleImageFiles(e.target.files));
const imgDrop = $("img-dropzone");
imgDrop.addEventListener("dragover", (e) => { e.preventDefault(); imgDrop.classList.add("dragover"); });
imgDrop.addEventListener("dragleave", () => imgDrop.classList.remove("dragover"));
imgDrop.addEventListener("drop", (e) => {
  e.preventDefault();
  imgDrop.classList.remove("dragover");
  handleImageFiles(e.dataTransfer.files);
});

// ---------- Video Analysis ----------
let selectedVideoFile = null;
$("video-file-input").addEventListener("change", (e) => {
  selectedVideoFile = e.target.files[0] || null;
  $("video-file-label").innerHTML = selectedVideoFile
    ? `Selected: <strong>${selectedVideoFile.name}</strong>`
    : "<strong>Choose a video file</strong> (.mp4, .mov, .avi, .mkv)";
  $("analyze-video-btn").disabled = !selectedVideoFile;
});

$("analyze-video-btn").addEventListener("click", async () => {
  if (!selectedVideoFile) return;
  ensureAudioContext();
  $("analyze-video-btn").disabled = true;
  $("video-loading").classList.remove("hidden");
  $("video-result-area").classList.add("hidden");

  const fd = new FormData();
  fd.append("file", selectedVideoFile);
  fd.append("ear_threshold", String(state.earThreshold));
  fd.append("mar_threshold", String(state.marThreshold));
  fd.append("ear_frames", String(state.earFrames));
  fd.append("mar_frames", String(state.marFrames));

  try {
    const res = await fetch("/api/analyze-video", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Video analysis failed");

    $("vid-frames").textContent = String(data.frames_processed);
    $("vid-drowsy").textContent = String(data.drowsy_events);
    $("vid-yawns").textContent = String(data.yawn_events);
    $("vid-extremes").textContent = `${data.min_ear !== null ? data.min_ear.toFixed(2) : "—"} / ${data.max_mar.toFixed(2)}`;
    $("vid-download-link").href = `/api/download-video/${data.video_id}`;

    $("video-result-area").classList.remove("hidden");
    drawChart($("video-chart-canvas"), data.timeline || []);

    if (data.alert_preview) {
      $("vid-alert-img").src = data.alert_preview;
      $("vid-preview-card").classList.remove("hidden");
    } else {
      $("vid-preview-card").classList.add("hidden");
    }

    if (data.drowsy_events > 0) playAlertTone("DROWSY");
    else if (data.yawn_events > 0) playAlertTone("YAWNING");
  } catch (err) {
    alert(err.message);
  } finally {
    $("video-loading").classList.add("hidden");
    $("analyze-video-btn").disabled = false;
  }
});

// ---------- Event Logs ----------
function renderLogsTable(rows) {
  const q = ($("log-search").value || "").trim().toLowerCase();
  const filtered = rows.filter((r) => {
    const hay = `${r.source} ${r.event_type} ${r.status}`.toLowerCase();
    const matchesSearch = !q || hay.includes(q);
    const matchesPill = state.logFilter === "ALL" || (r.status || "").toUpperCase().includes(state.logFilter);
    return matchesSearch && matchesPill;
  });

  const tbody = $("logs-tbody");
  if (filtered.length === 0) {
    tbody.innerHTML = '<tr><td colspan="7" class="subtitle" style="text-align:center; padding:1.6rem;">No matching events recorded.</td></tr>';
    return;
  }

  tbody.innerHTML = filtered
    .map((r) => {
      const st = r.status || "";
      const bCls = st.includes("DROWSY")
        ? "badge-danger"
        : st.includes("YAWN")
        ? "badge-warn"
        : st === "ALERT"
        ? "badge-ok"
        : "badge-muted";
      return `
        <tr>
          <td>${r.timestamp || ""}</td>
          <td>${r.source || ""}</td>
          <td>${r.event_type || ""}</td>
          <td style="font-family:'JetBrains Mono',monospace;">${r.ear || ""}</td>
          <td style="font-family:'JetBrains Mono',monospace;">${r.mar || ""}</td>
          <td><span class="badge ${bCls}">${st}</span></td>
          <td class="subtitle">${r.details || ""}</td>
        </tr>
      `;
    })
    .join("");
}

async function loadLogs() {
  try {
    const res = await fetch("/api/logs");
    const data = await res.json();
    $("log-total").textContent = String(data.total);
    $("log-drowsy").textContent = String(data.drowsy);
    $("log-yawns").textContent = String(data.yawning);
    state.logsCache = data.events || [];
    renderLogsTable(state.logsCache);
  } catch (_) {}
}

document.querySelectorAll(".filter-pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    document.querySelectorAll(".filter-pill").forEach((p) => p.classList.toggle("active", p === pill));
    state.logFilter = pill.dataset.filter;
    renderLogsTable(state.logsCache);
  });
});

$("log-search").addEventListener("input", () => renderLogsTable(state.logsCache));
$("refresh-logs-btn").addEventListener("click", loadLogs);
$("clear-logs-btn").addEventListener("click", async () => {
  await fetch("/api/logs", { method: "DELETE" });
  loadLogs();
});

// Boot
syncSettingsUI();
populateCameras();
initFaceLandmarker();
