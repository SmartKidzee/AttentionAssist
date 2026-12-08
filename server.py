"""
Production FastAPI Web Server for Driver Drowsiness & Yawning Detection.

Serves the modern single-page web application (`static/`) and exposes:
  - WS   /ws/detect                 Real-time binary JPEG frame analysis + telemetry JSON
  - POST /api/analyze-image         Single-image fatigue evaluation
  - POST /api/analyze-video         Recorded clip temporal analysis + annotated MP4 export
  - GET  /api/download-video/{id}   Download processed video clip
  - GET  /api/logs                  Recent CSV event history & counts
  - GET  /api/logs/export           Download CSV audit file
  - DELETE /api/logs                Clear CSV event history
  - GET  /health                    Health check endpoint
"""

import base64
import json
from pathlib import Path
import tempfile
import time
from typing import Dict, List
import uuid

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel
import uvicorn

from app import fit_image_for_processing
from drowsiness_detector.config import DetectorConfig
from drowsiness_detector.detector import DrowsinessDetector
from drowsiness_detector.event_logger import EventLogger
from drowsiness_detector.visualizer import draw_overlay

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
LOG_DIR = BASE_DIR / "logs"
VIDEO_TEMP_DIR = Path(tempfile.gettempdir()) / "vigildrive_videos"
VIDEO_TEMP_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="VigilDrive — Driver Drowsiness Detection", version="2.0.0")
event_logger = EventLogger(LOG_DIR)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _encode_b64_jpeg(frame_bgr: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _encode_b64_png(frame_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", frame_bgr)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _normalize_points(points, width: int, height: int) -> List[List[float]]:
    if width <= 0 or height <= 0:
        return []
    return [[round(x / width, 4), round(y / height, 4)] for x, y in points]


@app.get("/")
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(str(index_path))


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


class ClientEventIn(BaseModel):
    source: str = "webcam:gpu"
    event_type: str
    ear: float
    mar: float
    status: str
    details: str = ""


@app.post("/api/events")
def record_client_event(payload: ClientEventIn) -> JSONResponse:
    """Persist drowsiness or yawning events detected by the browser GPU FaceLandmarker."""
    event_logger.log_event(
        source=payload.source,
        event_type=payload.event_type,
        ear=payload.ear,
        mar=payload.mar,
        status=payload.status,
        details=payload.details,
    )
    return JSONResponse({"status": "logged"})


@app.websocket("/ws/detect")
async def websocket_detect(websocket: WebSocket) -> None:
    """Receive binary JPEG frames from the browser webcam and stream landmark telemetry."""
    await websocket.accept()
    config = DetectorConfig(log_dir=LOG_DIR)
    detector = DrowsinessDetector(config)
    detector.warmup()

    prev_drowsy = False
    prev_yawn = False
    last_time = time.perf_counter()
    fps = 0.0

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if "text" in message and message["text"] is not None:
                try:
                    payload = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue

                msg_type = payload.get("type")
                if msg_type == "config":
                    config.ear_threshold = float(payload.get("ear_threshold", config.ear_threshold))
                    config.mar_threshold = float(payload.get("mar_threshold", config.mar_threshold))
                    config.ear_consec_frames = int(payload.get("ear_frames", config.ear_consec_frames))
                    config.mar_consec_frames = int(payload.get("mar_frames", config.mar_consec_frames))
                    await websocket.send_json({"type": "config_ack"})
                elif msg_type == "reset":
                    detector.reset_counters()
                    prev_drowsy = False
                    prev_yawn = False
                    await websocket.send_json({"type": "reset_ack"})
                continue

            raw_bytes = message.get("bytes")
            if not raw_bytes:
                continue

            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            now = time.perf_counter()
            dt = now - last_time
            if dt > 0:
                fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0 else (1.0 / dt)
            last_time = now

            h, w = frame.shape[:2]
            analysis = detector.process_frame(frame, single_image=False)

            drowsy_onset = analysis.is_drowsy and not prev_drowsy
            yawn_onset = analysis.is_yawning and not prev_yawn
            if drowsy_onset:
                event_logger.log_event(
                    source="webcam:browser",
                    event_type="DROWSY_DETECTED",
                    ear=analysis.avg_ear,
                    mar=analysis.mar,
                    status=analysis.status,
                    details=f"streak={analysis.drowsy_frames}",
                )
            if yawn_onset:
                event_logger.log_event(
                    source="webcam:browser",
                    event_type="YAWNING_DETECTED",
                    ear=analysis.avg_ear,
                    mar=analysis.mar,
                    status=analysis.status,
                    details=f"streak={analysis.yawn_frames}",
                )
            prev_drowsy = analysis.is_drowsy
            prev_yawn = analysis.is_yawning

            await websocket.send_json(
                {
                    "type": "telemetry",
                    "face_detected": analysis.face_detected,
                    "ear": round(analysis.avg_ear, 4),
                    "left_ear": round(analysis.left_ear, 4),
                    "right_ear": round(analysis.right_ear, 4),
                    "mar": round(analysis.mar, 4),
                    "is_drowsy": analysis.is_drowsy,
                    "is_yawning": analysis.is_yawning,
                    "drowsy_onset": drowsy_onset,
                    "yawn_onset": yawn_onset,
                    "status": analysis.status,
                    "drowsy_frames": analysis.drowsy_frames,
                    "yawn_frames": analysis.yawn_frames,
                    "drowsy_events": analysis.total_drowsy_events,
                    "yawn_events": analysis.total_yawn_events,
                    "fps": round(fps, 1),
                    "left_eye": _normalize_points(analysis.left_eye_points, w, h),
                    "right_eye": _normalize_points(analysis.right_eye_points, w, h),
                    "mouth": _normalize_points(analysis.mouth_points, w, h),
                }
            )
    except WebSocketDisconnect:
        pass
    finally:
        detector.close()


@app.post("/api/analyze-image")
async def analyze_image(
    file: UploadFile = File(...),
    ear_threshold: float = Form(0.23),
    mar_threshold: float = Form(0.55),
) -> JSONResponse:
    """Analyze an uploaded driver photo and return metrics + annotated image."""
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(status_code=400, detail="Invalid or unreadable image file.")

    frame = fit_image_for_processing(decoded)
    config = DetectorConfig(ear_threshold=ear_threshold, mar_threshold=mar_threshold, log_dir=LOG_DIR)

    with DrowsinessDetector(config) as detector:
        analysis = detector.process_frame(frame, single_image=True)

    annotated = draw_overlay(
        frame,
        analysis,
        config,
        muted=False,
        source_label=f"IMG: {(file.filename or 'upload')[:16]}",
    )

    event_logger.log_event(
        source=f"upload:{file.filename or 'image'}",
        event_type="IMAGE_ANALYSIS",
        ear=analysis.avg_ear,
        mar=analysis.mar,
        status=analysis.status,
    )

    return JSONResponse(
        {
            "filename": file.filename or "image.png",
            "face_detected": analysis.face_detected,
            "status": analysis.status,
            "ear": round(analysis.avg_ear, 4),
            "left_ear": round(analysis.left_ear, 4),
            "right_ear": round(analysis.right_ear, 4),
            "mar": round(analysis.mar, 4),
            "is_drowsy": analysis.is_drowsy,
            "is_yawning": analysis.is_yawning,
            "original_image": _encode_b64_jpeg(frame, quality=88),
            "annotated_image": _encode_b64_png(annotated),
        }
    )


@app.post("/api/analyze-video")
async def analyze_video(
    file: UploadFile = File(...),
    ear_threshold: float = Form(0.23),
    mar_threshold: float = Form(0.55),
    ear_frames: int = Form(18),
    mar_frames: int = Form(12),
) -> JSONResponse:
    """Analyze an uploaded video clip temporally and save an annotated MP4 for download."""
    raw = await file.read()
    suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
    video_id = uuid.uuid4().hex[:12]

    in_path = VIDEO_TEMP_DIR / f"{video_id}_in{suffix}"
    out_path = VIDEO_TEMP_DIR / f"{video_id}_out.mp4"
    in_path.write_bytes(raw)

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        in_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Unable to open uploaded video file.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    config = DetectorConfig(
        ear_threshold=ear_threshold,
        mar_threshold=mar_threshold,
        ear_consec_frames=ear_frames,
        mar_consec_frames=mar_frames,
        log_dir=LOG_DIR,
    )

    processed = 0
    min_ear = 1.0
    max_mar = 0.0
    prev_drowsy = False
    prev_yawn = False
    timeline: List[Dict[str, float]] = []
    alert_preview = ""

    try:
        with DrowsinessDetector(config) as detector:
            detector.warmup()
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                processed += 1
                analysis = detector.process_frame(frame, single_image=False)

                if analysis.face_detected:
                    min_ear = min(min_ear, analysis.avg_ear)
                    max_mar = max(max_mar, analysis.mar)

                if processed % 2 == 0 or analysis.is_drowsy or analysis.is_yawning:
                    timeline.append(
                        {
                            "step": processed,
                            "ear": round(analysis.avg_ear, 4),
                            "mar": round(analysis.mar, 4),
                        }
                    )

                if analysis.is_drowsy and not prev_drowsy:
                    event_logger.log_event(
                        source=f"video:{file.filename or 'clip'}",
                        event_type="DROWSY_DETECTED",
                        ear=analysis.avg_ear,
                        mar=analysis.mar,
                        status=analysis.status,
                    )
                if analysis.is_yawning and not prev_yawn:
                    event_logger.log_event(
                        source=f"video:{file.filename or 'clip'}",
                        event_type="YAWNING_DETECTED",
                        ear=analysis.avg_ear,
                        mar=analysis.mar,
                        status=analysis.status,
                    )
                prev_drowsy = analysis.is_drowsy
                prev_yawn = analysis.is_yawning

                annotated = draw_overlay(
                    frame,
                    analysis,
                    config,
                    fps=fps,
                    muted=False,
                    source_label=f"VID: {(file.filename or 'clip')[:14]}",
                )
                writer.write(annotated)

                if not alert_preview and (analysis.is_drowsy or analysis.is_yawning):
                    alert_preview = _encode_b64_jpeg(annotated, quality=85)

            drowsy_count = detector.total_drowsy_events
            yawn_count = detector.total_yawn_events
    finally:
        cap.release()
        writer.release()
        in_path.unlink(missing_ok=True)

    return JSONResponse(
        {
            "video_id": video_id,
            "filename": file.filename or "clip.mp4",
            "frames_processed": processed,
            "drowsy_events": drowsy_count,
            "yawn_events": yawn_count,
            "min_ear": round(min_ear, 4) if min_ear <= 1.0 else None,
            "max_mar": round(max_mar, 4),
            "timeline": timeline[-160:],
            "alert_preview": alert_preview,
        }
    )


@app.get("/api/download-video/{video_id}")
def download_video(video_id: str) -> FileResponse:
    if not video_id.isalnum():
        raise HTTPException(status_code=400, detail="Invalid video id")
    out_path = VIDEO_TEMP_DIR / f"{video_id}_out.mp4"
    if not out_path.exists():
        raise HTTPException(status_code=404, detail="Processed video not found or expired")
    return FileResponse(str(out_path), media_type="video/mp4", filename=f"annotated_{video_id}.mp4")


@app.get("/api/logs")
def get_logs(limit: int = 200) -> JSONResponse:
    events = event_logger.read_recent_events(limit=limit)
    drowsy = sum(1 for e in events if "DROWSY" in e.get("status", ""))
    yawning = sum(1 for e in events if "YAWN" in e.get("status", ""))
    return JSONResponse(
        {
            "total": len(events),
            "drowsy": drowsy,
            "yawning": yawning,
            "events": events,
        }
    )


@app.get("/api/logs/export")
def export_logs() -> Response:
    if not event_logger.csv_path.exists():
        event_logger._ensure_csv_header()
    return Response(
        content=event_logger.csv_path.read_bytes(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=drowsiness_events.csv"},
    )


@app.delete("/api/logs")
def clear_logs() -> JSONResponse:
    event_logger.csv_path.unlink(missing_ok=True)
    event_logger._ensure_csv_header()
    return JSONResponse({"status": "cleared"})


if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
