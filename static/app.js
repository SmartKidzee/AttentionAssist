(() => {
  "use strict";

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
    streaming: false,
    stream: null,
    ws: null,
    awaitingFrame: false,
    rafId: null,
    lastSendTs: 0,
    lastSoundTs: 0,
    audioCtx: null,
    history: [],
    logsCache: [],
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
    const nowMs = performance.now();
    if (nowMs - state.lastSoundTs < 2400) return;
    state.lastSoundTs = nowMs;

    ensureAudioContext();
    if (!state.audioCtx) return;

    const ctx = state.audioCtx;
    const beep = (freq, startOffset, duration) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.value = freq;
      const t0 = ctx.currentTime + startOffset;
      gain.gain.setValueAtTime(0.001, t0);
      gain.gain.exponentialRampToValueAtTime(0.22, t0 + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, t0 + duration);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(t0);
      osc.stop(t0 + duration + 0.02);
    };

    if (kind === "DROWSY") {
      beep(880, 0, 0.14);
      beep(880, 0.2, 0.14);
    } else {
      beep(587.33, 0, 0.22);
    }
  }

  // ---------- Navigation & Theme ----------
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

  // ---------- Settings Drawer ----------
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

  // ---------- Live Webcam & WebSocket ----------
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

  function setConnectionPill(mode, label) {
    const pill = $("global-conn-pill");
    pill.className = `conn-pill ${mode}`;
    $("global-conn-text").textContent = label;
  }

  function updateMirrorState() {
    state.mirror = $("mirror-toggle").checked;
    $("webcam-video").classList.toggle("mirrored", state.mirror);
  }
  $("mirror-toggle").addEventListener("change", updateMirrorState);

  const captureCanvas = document.createElement("canvas");
  const captureCtx = captureCanvas.getContext("2d");

  async function startWebcam() {
    ensureAudioContext();
    $("cam-error-msg").classList.add("hidden");

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      $("cam-error-msg").textContent = "Browser camera access requires HTTPS or localhost.";
      $("cam-error-msg").classList.remove("hidden");
      return;
    }

    const deviceId = $("camera-select").value;
    const videoConstraints = {
      width: { ideal: 640 },
      height: { ideal: 480 },
      frameRate: { ideal: 24, max: 30 },
    };
    if (deviceId) videoConstraints.deviceId = { exact: deviceId };

    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: false,
      });
    } catch (err) {
      $("cam-error-msg").textContent = `Camera permission error: ${err.message}`;
      $("cam-error-msg").classList.remove("hidden");
      return;
    }

    await populateCameras();
    const video = $("webcam-video");
    video.srcObject = state.stream;
    await video.play();
    updateMirrorState();

    $("cam-placeholder").classList.add("hidden");
    $("hud-fps").classList.remove("hidden");
    $("snapshot-btn").disabled = false;
    $("toggle-cam-btn").textContent = "Stop Webcam";
    setConnectionPill("live", "Monitoring");

    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    state.ws = new WebSocket(`${proto}//${location.host}/ws/detect`);
    state.ws.onopen = () => {
      syncSettingsUI();
      state.streaming = true;
      state.awaitingFrame = false;
      requestAnimationFrame(pumpFrame);
    };
    state.ws.onmessage = (event) => {
      state.awaitingFrame = false;
      const data = JSON.parse(event.data);
      if (data.type === "telemetry") {
        handleTelemetry(data);
      }
    };
    state.ws.onerror = () => {
      $("cam-error-msg").textContent = "WebSocket connection interrupted.";
      $("cam-error-msg").classList.remove("hidden");
    };
    state.ws.onclose = () => {
      if (state.streaming) stopWebcam();
    };
  }

  function stopWebcam() {
    state.streaming = false;
    state.awaitingFrame = false;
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

    const overlay = $("overlay-canvas");
    const octx = overlay.getContext("2d");
    octx.clearRect(0, 0, overlay.width, overlay.height);

    $("cam-placeholder").classList.remove("hidden");
    $("hud-fps").classList.add("hidden");
    $("hud-alert-banner").classList.add("hidden");
    $("video-stage").classList.remove("alert-drowsy", "alert-yawning");
    $("snapshot-btn").disabled = true;
    $("toggle-cam-btn").textContent = "Start Webcam";
    setConnectionPill("idle", "Idle");
    resetTelemetryUI();
  }

  function pumpFrame(ts) {
    if (!state.streaming) return;
    state.rafId = requestAnimationFrame(pumpFrame);

    const video = $("webcam-video");
    if (
      state.awaitingFrame ||
      !state.ws ||
      state.ws.readyState !== WebSocket.OPEN ||
      video.videoWidth === 0 ||
      ts - state.lastSendTs < 66
    ) {
      return;
    }

    state.lastSendTs = ts;
    captureCanvas.width = 480;
    captureCanvas.height = Math.round((video.videoHeight / video.videoWidth) * 480) || 360;

    captureCtx.save();
    if (state.mirror) {
      captureCtx.translate(captureCanvas.width, 0);
      captureCtx.scale(-1, 1);
    }
    captureCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
    captureCtx.restore();

    state.awaitingFrame = true;
    captureCanvas.toBlob(
      (blob) => {
        if (blob && state.ws && state.ws.readyState === WebSocket.OPEN) {
          state.ws.send(blob);
        } else {
          state.awaitingFrame = false;
        }
      },
      "image/jpeg",
      0.72
    );
  }

  function drawOverlayLandmarks(data) {
    const canvas = $("overlay-canvas");
    const stage = $("video-stage");
    if (canvas.width !== stage.clientWidth || canvas.height !== stage.clientHeight) {
      canvas.width = stage.clientWidth;
      canvas.height = stage.clientHeight;
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!data.face_detected) return;

    const drawPoly = (pts, color) => {
      if (!pts || pts.length === 0) return;
      ctx.beginPath();
      pts.forEach(([nx, ny], i) => {
        const x = nx * canvas.width;
        const y = ny * canvas.height;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.closePath();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = color;
      pts.forEach(([nx, ny]) => {
        ctx.beginPath();
        ctx.arc(nx * canvas.width, ny * canvas.height, 2.2, 0, Math.PI * 2);
        ctx.fill();
      });
    };

    const eyeColor = data.is_drowsy ? "#ef4444" : "#10b981";
    const mouthColor = data.is_yawning ? "#f59e0b" : "#3b82f6";
    drawPoly(data.left_eye, eyeColor);
    drawPoly(data.right_eye, eyeColor);
    drawPoly(data.mouth, mouthColor);
  }

  function handleTelemetry(data) {
    drawOverlayLandmarks(data);
    $("hud-fps").textContent = `${data.fps.toFixed(1)} FPS`;

    const stage = $("video-stage");
    const banner = $("hud-alert-banner");
    const statusCard = $("status-card");

    stage.classList.remove("alert-drowsy", "alert-yawning");
    statusCard.classList.remove("state-idle", "state-ok", "state-warn", "state-danger");
    banner.classList.add("hidden");
    banner.classList.remove("yawn");

    if (!data.face_detected) {
      statusCard.classList.add("state-idle");
      $("status-title").textContent = "No Face Detected";
      $("status-desc").textContent = "Keep driver face centered and well-lit.";
      setConnectionPill("live", "Scanning");
    } else if (data.is_drowsy) {
      stage.classList.add("alert-drowsy");
      statusCard.classList.add("state-danger");
      $("status-title").textContent = data.is_yawning ? "Drowsiness & Yawning" : "Drowsiness Alert";
      $("status-desc").textContent = "Eyes closed below EAR threshold!";
      banner.textContent = "WAKE UP · DROWSINESS DETECTED";
      banner.classList.remove("hidden");
      setConnectionPill("alert", "Alert");
      playAlertTone("DROWSY");
    } else if (data.is_yawning) {
      stage.classList.add("alert-yawning");
      statusCard.classList.add("state-warn");
      $("status-title").textContent = "Yawning Detected";
      $("status-desc").textContent = "Mouth opening exceeded MAR threshold.";
      banner.textContent = "FATIGUE WARNING · YAWNING";
      banner.classList.remove("hidden");
      banner.classList.add("yawn");
      setConnectionPill("alert", "Yawning");
      playAlertTone("YAWNING");
    } else {
      statusCard.classList.add("state-ok");
      $("status-title").textContent = "Driver Attentive";
      $("status-desc").textContent = "Eye and mouth metrics are within safe range.";
      setConnectionPill("live", "Monitoring");
    }

    $("ear-value").textContent = data.ear.toFixed(3);
    $("left-ear-val").textContent = data.left_ear.toFixed(3);
    $("right-ear-val").textContent = data.right_ear.toFixed(3);
    $("mar-value").textContent = data.mar.toFixed(3);
    $("yawn-streak-val").textContent = String(data.yawn_frames);
    $("drowsy-count-val").textContent = String(data.drowsy_events);
    $("yawn-count-val").textContent = String(data.yawn_events);

    const earPct = Math.min(100, Math.max(0, (data.ear / 0.45) * 100));
    $("ear-fill").style.width = `${earPct}%`;
    const eyeClosed = data.face_detected && data.ear < state.earThreshold;
    $("ear-fill").style.background = !data.face_detected ? "#64748b" : eyeClosed ? "var(--danger)" : "var(--ok)";
    $("ear-badge").className = `badge ${!data.face_detected ? "badge-muted" : eyeClosed ? "badge-danger" : "badge-ok"}`;
    $("ear-badge").textContent = !data.face_detected ? "No Face" : eyeClosed ? "Closed" : "Open";

    const marPct = Math.min(100, Math.max(0, data.mar * 100));
    $("mar-fill").style.width = `${marPct}%`;
    const mouthOpen = data.face_detected && data.mar > state.marThreshold;
    $("mar-fill").style.background = !data.face_detected ? "#64748b" : mouthOpen ? "var(--warn)" : "var(--primary)";
    $("mar-badge").className = `badge ${!data.face_detected ? "badge-muted" : mouthOpen ? "badge-warn" : "badge-ok"}`;
    $("mar-badge").textContent = !data.face_detected ? "No Face" : mouthOpen ? "Yawning" : "Normal";

    state.history.push({ ear: data.ear, mar: data.mar });
    if (state.history.length > 60) state.history.shift();
    drawChart($("live-chart-canvas"), state.history);
  }

  function resetTelemetryUI() {
    $("status-card").className = "panel status-card state-idle";
    $("status-title").textContent = "Waiting for Camera";
    $("status-desc").textContent = "Start the webcam or test an image in Image Demo.";
    $("ear-value").textContent = "0.000";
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

  $("reset-counters-btn").addEventListener("click", () => {
    state.history = [];
    drawChart($("live-chart-canvas"), state.history);
    $("drowsy-count-val").textContent = "0";
    $("yawn-count-val").textContent = "0";
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ type: "reset" }));
    }
  });

  $("snapshot-btn").addEventListener("click", async () => {
    const video = $("webcam-video");
    if (!video.videoWidth) return;
    captureCanvas.width = video.videoWidth;
    captureCanvas.height = video.videoHeight;
    captureCtx.save();
    if (state.mirror) {
      captureCtx.translate(captureCanvas.width, 0);
      captureCtx.scale(-1, 1);
    }
    captureCtx.drawImage(video, 0, 0);
    captureCtx.restore();

    captureCanvas.toBlob(async (blob) => {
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
    }, "image/jpeg", 0.9);
  });

  // ---------- Canvas Chart Renderer ----------
  function drawChart(canvas, points) {
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 320;
    const height = parseInt(canvas.getAttribute("height"), 10) || 120;
    canvas.width = width * dpr;
    canvas.height = height * dpr;

    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    const styles = getComputedStyle(document.documentElement);
    const borderCol = styles.getPropertyValue("--border").trim() || "#27272a";
    const okCol = styles.getPropertyValue("--ok").trim() || "#10b981";
    const primaryCol = styles.getPropertyValue("--primary").trim() || "#3b82f6";
    const dangerCol = styles.getPropertyValue("--danger").trim() || "#ef4444";
    const warnCol = styles.getPropertyValue("--warn").trim() || "#f59e0b";

    const pad = 8;
    const w = width - pad * 2;
    const h = height - pad * 2;

    // Subtle gridlines
    ctx.strokeStyle = borderCol;
    ctx.lineWidth = 1;
    [0.25, 0.5, 0.75].forEach((frac) => {
      const y = pad + h * (1 - frac);
      ctx.beginPath();
      ctx.moveTo(pad, y);
      ctx.lineTo(pad + w, y);
      ctx.stroke();
    });

    // Threshold dashed lines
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
      ctx.lineWidth = 2;
      ctx.stroke();
    };

    drawSeries("ear", okCol);
    drawSeries("mar", primaryCol);
  }

  // ---------- Image Upload Demo ----------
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
      <div class="panel" style="padding:0.9rem;">
        <div class="metric-head">
          <span class="card-kicker">Result</span>
          ${statusBadge}
        </div>
        <div style="margin:0.6rem 0;">
          <div class="card-kicker">Avg EAR (L / R)</div>
          <div class="mono-sm">${data.ear.toFixed(3)}</div>
          <div class="sub-metrics">${data.left_ear.toFixed(3)} / ${data.right_ear.toFixed(3)}</div>
        </div>
        <div style="margin:0.6rem 0 0.9rem;">
          <div class="card-kicker">Mouth MAR</div>
          <div class="mono-sm">${data.mar.toFixed(3)}</div>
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
      card.className = "panel";
      card.innerHTML = `<div class="panel-head"><h3>${file.name}</h3></div><p class="muted">Analyzing...</p>`;
      list.appendChild(card);

      try {
        const res = await fetch("/api/analyze-image", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Failed");

        if (data.is_drowsy) playAlertTone("DROWSY");
        else if (data.is_yawning) playAlertTone("YAWNING");

        card.innerHTML = `
          <div class="panel-head"><h3>${data.filename}</h3></div>
          <div class="compare-grid">${renderImageCompareHTML(data)}</div>
        `;
      } catch (err) {
        card.innerHTML = `<div class="panel-head"><h3>${file.name}</h3></div><p class="error-inline">${err.message}</p>`;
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

  // ---------- Video Upload ----------
  let selectedVideoFile = null;
  $("video-file-input").addEventListener("change", (e) => {
    selectedVideoFile = e.target.files[0] || null;
    $("video-file-label").innerHTML = selectedVideoFile
      ? `Selected: <strong>${selectedVideoFile.name}</strong>`
      : "<strong>Choose a video clip</strong> (.mp4, .mov, .avi, .mkv)";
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
    const filtered = q
      ? rows.filter((r) => `${r.source} ${r.event_type} ${r.status}`.toLowerCase().includes(q))
      : rows;

    const tbody = $("logs-tbody");
    if (filtered.length === 0) {
      tbody.innerHTML = '<tr><td colspan="7" class="muted" style="text-align:center; padding:1.5rem;">No matching events recorded.</td></tr>';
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
            <td class="muted">${r.details || ""}</td>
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

  $("log-search").addEventListener("input", () => renderLogsTable(state.logsCache));
  $("refresh-logs-btn").addEventListener("click", loadLogs);
  $("clear-logs-btn").addEventListener("click", async () => {
    await fetch("/api/logs", { method: "DELETE" });
    loadLogs();
  });

  // Initial setup
  syncSettingsUI();
  populateCameras();
})();
