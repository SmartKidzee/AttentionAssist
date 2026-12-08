# VigilDrive — Driver Drowsiness & Yawning Detection

A modern, production-ready **Driver Drowsiness Detection** web application powered by **FastAPI**, **WebSockets**, **OpenCV**, **MediaPipe Face Mesh**, and a custom **HTML5 / CSS / JavaScript** dashboard.

### Why This Architecture
- **Zero WebRTC Buffering**: Uses native browser `getUserMedia` + binary JPEG WebSocket streaming (`/ws/detect`), rendering smooth 60 FPS video in the browser with real-time Python MediaPipe Face Mesh landmark overlays and adaptive backpressure.
- **Modern Web UI**: Custom responsive interface with top navigation, dark/light theme switcher, real-time EAR/MAR gauge cards, scrolling signal chart, slide-over calibration drawer, and Web Audio API alerts.
- **Multi-Input Demo Ready**: Supports **Live Browser Webcam**, **Image Upload Demo** (single/batch + PNG download), **Video Clip Analysis** (timeline chart + annotated MP4 download), and **CSV Event Logs**.

---

## Project Structure

```text
CVproject/
├── server.py                     # FastAPI server (WebSocket + REST API + SPA hosting)
├── static/
│   ├── index.html                # Modern single-page web UI
│   ├── styles.css                # Dark & Light theme design system
│   └── app.js                    # 60fps webcam capture, canvas overlay, charts & audio
├── drowsiness_detector/
│   ├── config.py                 # Thresholds, Face Mesh landmark indices, colors
│   ├── metrics.py                # Eye Aspect Ratio (EAR) & Mouth Aspect Ratio (MAR)
│   ├── detector.py               # MediaPipe Face Mesh & temporal/image state machine
│   ├── visualizer.py             # OpenCV HUD overlay for images/videos
│   ├── alerts.py                 # Alert tone helpers
│   └── event_logger.py           # CSV event history + runtime logging
├── app.py                        # Optional local OpenCV CLI runner
├── tests/test_drowsiness.py      # Unit, FastAPI, and WebSocket tests
├── Dockerfile                    # Ready for Hugging Face Spaces & Render
├── render.yaml                   # 1-click free deploy config for Render
└── requirements.txt              # Production dependencies
```

---

## Run Locally

```bash
source .venv/bin/activate
python server.py
```

Open **`http://localhost:8000`** in Chrome, Safari, or Edge.

Run tests:
```bash
pytest -v
```

---

## Deploy Live for Free (from GitHub)

Both options below give a free **HTTPS** URL (required by browsers for webcam access on remote sites):

### Option 1: Hugging Face Spaces (Free, Always-On Docker, Zero Cold-Start Sleep)
1. Push this repo to **GitHub**.
2. Create a new Space on **[huggingface.co/spaces](https://huggingface.co/spaces)**:
   - Select **Docker** as the Space SDK (**Blank** template).
   - Connect your GitHub repo or push this directory via git (`Dockerfile` already exposes port `7860`).
3. Your live app opens automatically on `https://huggingface.co/spaces/<USER>/<SPACE>` with HTTPS webcam support.

### Option 2: Render.com (Free Web Service via `render.yaml`)
1. Push this repo to **GitHub**.
2. Go to **[dashboard.render.com](https://dashboard.render.com/)** → **New +** → **Blueprint** (or **Web Service**).
3. Connect your GitHub repo — Render detects `render.yaml` + `Dockerfile` automatically and deploys on the **Free** plan with an `https://<app>.onrender.com` URL.
