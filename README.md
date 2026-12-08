# Driver Drowsiness & Yawning Detection (Streamlit + OpenCV + MediaPipe)

A clean, modular, production-ready **Driver Drowsiness Detection** web application built with **Streamlit**, **OpenCV**, and **MediaPipe Face Mesh**.

### Features
- **Multi-Page Interface (`st.navigation`)**:
  - **Project Overview**: Architecture summary, EAR/MAR mathematical formulas, active calibration status, and quick module links
  - **Live Webcam**: Three capture modes — **Local Direct Camera** (zero-buffering OpenCV capture on macOS/Windows), **Browser WebRTC** (cloud/remote streaming with `640x480` constraints, pre-warmed MediaPipe, and STUN toggle), and **Camera Snapshot** fallback
  - **Image Inspection**: Upload single or batch driver photos with side-by-side landmark overlays and downloadable PNGs
  - **Video Analysis**: Temporal drowsiness/yawning evaluation with EAR/MAR timeline chart and downloadable `.mp4`
  - **Event Logs**: Persistent CSV event log (`logs/drowsiness_events.csv`) with export and reset controls
- **Browser Audio Alerts**: Synthesized WAV chime played directly in the browser (with mute toggle)

---

## Project Structure

```text
CVproject/
├── streamlit_app.py              # Multi-page Streamlit router & entry point
├── app_state.py                  # Shared cached resources, presets, sidebar calibration
├── ui_components.py              # Clean UI styling, metric cards, and Altair charts
├── pages_ui/
│   ├── overview.py               # Home page: project overview & metric equations
│   ├── live_monitor.py           # Live webcam (Local OpenCV + WebRTC + Snapshot)
│   ├── image_demo.py             # Single & batch image inspection
│   ├── video_analysis.py         # Video clip analysis & timeline
│   └── event_logs.py             # Event audit table & CSV export
├── app.py                        # Optional local CLI & OpenCV desktop runner
├── drowsiness_detector/
│   ├── config.py                 # Thresholds, Face Mesh landmark indices, colors
│   ├── metrics.py                # Eye Aspect Ratio (EAR) & Mouth Aspect Ratio (MAR)
│   ├── detector.py               # MediaPipe Face Mesh & temporal/image state machine
│   ├── visualizer.py             # Clean HUD overlay, contours, progress bars, banners
│   ├── alerts.py                 # Browser WAV generator + local audio alert manager
│   └── event_logger.py           # CSV event history + runtime logging
├── tests/
│   └── test_drowsiness.py        # Automated unit & integration tests
├── .streamlit/config.toml        # Streamlit server & dark theme configuration
├── .github/workflows/ci.yml      # GitHub Actions CI (runs pytest on push/PR)
├── packages.txt                  # System apt packages for Streamlit Community Cloud
├── requirements.txt              # Cloud production dependencies
├── requirements-desktop.txt      # Optional desktop-only extras
├── runtime.txt                   # Python 3.10 runtime hint
└── Dockerfile                    # Container build for Hugging Face Spaces / Render
```

---

## Run Locally

```bash
source .venv/bin/activate
streamlit run streamlit_app.py
```

Open `http://localhost:8501` in your browser.

Run tests:
```bash
pytest -v
```

---

## Deploy Live for Free (GitHub + Streamlit Community Cloud)

### Step 1: Push to GitHub
```bash
git init
git add .
git commit -m "Initial commit: Driver Drowsiness Detection Streamlit app"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
git push -u origin main
```

### Step 2: Deploy on Streamlit Community Cloud (100% Free)
1. Go to **[share.streamlit.io](https://share.streamlit.io/)** and sign in with your **GitHub** account.
2. Click **"Create app"** → **"Yup, I have an app"**.
3. Select:
   - **Repository**: `<YOUR_USERNAME>/<YOUR_REPO_NAME>`
   - **Branch**: `main`
   - **Main file path**: `streamlit_app.py`
4. Click **"Advanced settings..."** and set **Python version** to **`3.10`** (matches `mediapipe==0.10.21` and `runtime.txt`).
5. Click **"Deploy!"** — Streamlit Cloud will automatically install `packages.txt` (`libgl1`, `libglib2.0-0`) and `requirements.txt`, and give you a public `https://<your-app>.streamlit.app` URL!

### Alternative Free Hosting: Hugging Face Spaces (Docker)
1. Create a new Space on **[huggingface.co/spaces](https://huggingface.co/spaces)** and select **Docker** as the SDK.
2. Push this repo (which already includes `Dockerfile`) to your Hugging Face Space remote, or connect your GitHub repo.
3.Note: Hugging Face Docker Spaces run on port `7860` by default — if deploying there, set `app_port: 8501` in the Space `README.md` YAML header.
