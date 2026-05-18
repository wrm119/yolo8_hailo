"""FastAPI application for YOLOv8 detection on Hailo-8."""
from __future__ import annotations
import io
import os
import time
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse, FileResponse

from .camera import CameraCapture, FrameBuffer
from .detector import YOLOv8Detector, draw_detections
from .video_manager import VideoManager

CONFIG_PATH = Path("/app/config.yaml")
MODEL_DIR = Path("/app/models")
UPLOAD_DIR = Path("/app/uploads")
RESULT_DIR = Path("/app/results")


def load_config() -> dict:
    if CONFIG_PATH.exists():
        cfg = yaml.safe_load(CONFIG_PATH.read_text()) or {}
    else:
        cfg = {}
    # CLI args (via env vars) override config file
    if os.environ.get("HAILO_MODEL_PATH"):
        cfg["model_path"] = os.environ["HAILO_MODEL_PATH"]
    if os.environ.get("HAILO_CONFIDENCE"):
        cfg["confidence"] = float(os.environ["HAILO_CONFIDENCE"])
    if os.environ.get("HAILO_IOU"):
        cfg["iou_threshold"] = float(os.environ["HAILO_IOU"])
    if os.environ.get("HAILO_VIDEO_SOURCE"):
        src = os.environ["HAILO_VIDEO_SOURCE"]
        if src.isdigit():
            cfg["camera_id"] = int(src)
            cfg["video_file"] = None
        elif src.startswith("/dev/video"):
            cfg["camera_id"] = src
            cfg["video_file"] = None
        else:
            cfg["video_file"] = src
            cfg["camera_id"] = None
    return cfg


config = load_config()
detector: Optional[YOLOv8Detector] = None
camera: Optional[CameraCapture] = None
frame_buffer = FrameBuffer(jpeg_quality=config.get("jpeg_quality", 70))
video_mgr = VideoManager(str(UPLOAD_DIR), str(RESULT_DIR))
_detection_thread: Optional[threading.Thread] = None
_running = False


def _init_detector():
    global detector
    model_path = config.get("model_path", str(MODEL_DIR / "yolov8s.hef"))
    detector = YOLOv8Detector(
        hef_path=model_path,
        score_thresh=config.get("confidence", 0.5),
        iou_thresh=config.get("iou_threshold", 0.45),
    )


def _detection_loop():
    global _running
    while _running:
        if camera and camera.is_running and detector:
            frame = camera.get_frame()
            if frame is not None:
                dets = detector.detect(frame)
                annotated = draw_detections(frame, dets)
                frame_buffer.update(annotated)
            else:
                time.sleep(0.01)
        else:
            time.sleep(0.1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global camera, _detection_thread, _running
    try:
        _init_detector()
    except Exception as e:
        print(f"[WARN] Detector init failed: {e}")
        print("       Image upload detection will be unavailable until Hailo device is ready.")

    video_file = config.get("video_file")
    cam_id = config.get("camera_id", 0)

    if video_file:
        camera = CameraCapture(
            camera_id=video_file,
            width=config.get("camera_width", 640),
            height=config.get("camera_height", 480),
        )
        if camera.start():
            _running = True
            _detection_thread = threading.Thread(target=_detection_loop, daemon=True)
            _detection_thread.start()
            print(f"[INFO] Video source: {video_file}")
        else:
            print(f"[WARN] Cannot open video: {video_file}")
    elif cam_id is not None:
        camera = CameraCapture(
            camera_id=cam_id,
            width=config.get("camera_width", 640),
            height=config.get("camera_height", 480),
        )
        if camera.start():
            _running = True
            _detection_thread = threading.Thread(target=_detection_loop, daemon=True)
            _detection_thread.start()
            print(f"[INFO] Camera {cam_id} started.")
        else:
            print(f"[WARN] Camera {cam_id} not available. MJPEG feed disabled.")
    else:
        print("[INFO] No video source specified. MJPEG feed disabled.")

    yield

    _running = False
    if camera:
        camera.stop()


app = FastAPI(title="Hailo YOLOv8 Detection", lifespan=lifespan)


@app.get("/health")
def health():
    from .hailo_inference import HAILO_AVAILABLE
    status = {
        "hailo_available": HAILO_AVAILABLE,
        "detector_loaded": detector is not None,
        "camera_running": camera.is_running if camera else False,
    }
    if HAILO_AVAILABLE:
        try:
            from hailo_platform import __version__ as hailo_version
            status["hailort_version"] = hailo_version
        except Exception:
            pass
    return status


@app.post("/api/detect")
async def detect_image(
    file: Optional[UploadFile] = File(None),
    realtime: Optional[str] = Form(None),
    confidence: Optional[float] = Form(None),
    iou: Optional[float] = Form(None),
):
    if detector is None:
        raise HTTPException(503, "Detector not initialized. Check /health for details.")

    conf = confidence if confidence is not None else config.get("confidence", 0.5)
    iou_val = iou if iou is not None else config.get("iou_threshold", 0.45)

    if file and file.filename:
        data = await file.read()
        arr = np.frombuffer(data, np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(400, "Invalid image file")
    elif realtime == "true" or file is None:
        if camera is None or not camera.is_running:
            raise HTTPException(503, "Camera not available")
        frame = camera.get_frame()
        if frame is None:
            raise HTTPException(503, "No frame available from camera")
    else:
        raise HTTPException(400, "Provide file or set realtime=true")

    t0 = time.time()
    dets = detector.detect(frame, score_thresh=conf, iou_thresh=iou_val)
    inference_ms = (time.time() - t0) * 1000

    h, w = frame.shape[:2]
    return {
        "success": True,
        "inference_time_ms": round(inference_ms, 1),
        "image_size": [w, h],
        "predictions": [
            {
                "class": d.class_name,
                "class_id": d.class_id,
                "confidence": round(d.score, 3),
                "bbox": [d.x1, d.y1, d.x2, d.y2],
            }
            for d in dets
        ],
    }


@app.get("/api/video_feed")
def video_feed():
    def generate():
        while True:
            jpeg = frame_buffer.get_jpeg()
            if jpeg:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
            time.sleep(1.0 / 15)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/config")
def get_config():
    return {
        "confidence": config.get("confidence", 0.5),
        "iou_threshold": config.get("iou_threshold", 0.45),
        "camera_id": config.get("camera_id", 0),
    }


@app.post("/api/config")
async def update_config(body: dict):
    if "confidence" in body:
        config["confidence"] = float(body["confidence"])
        if detector:
            detector.score_thresh = config["confidence"]
    if "iou_threshold" in body:
        config["iou_threshold"] = float(body["iou_threshold"])
        if detector:
            detector.iou_thresh = config["iou_threshold"]
    return {"status": "success"}


@app.post("/api/video/upload")
async def upload_video(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(400, "No file provided")
    data = await file.read()
    video_mgr.save_upload(file.filename, data)
    return {"status": "success", "filename": file.filename}


@app.get("/api/video/list")
def list_videos():
    return video_mgr.list_videos()


@app.post("/api/video/analyze")
async def analyze_video(body: dict):
    if detector is None:
        raise HTTPException(503, "Detector not initialized")
    filename = body.get("filename")
    if not filename:
        raise HTTPException(400, "filename required")
    confidence = body.get("confidence", config.get("confidence", 0.5))
    try:
        job_id = video_mgr.start_analysis(
            filename, detector.detect, draw_detections, confidence
        )
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    return {"job_id": job_id, "status": "started"}


@app.get("/api/video/status")
def video_status(job_id: Optional[str] = None):
    return video_mgr.get_status(job_id)


@app.get("/api/video/download/{filename}")
def download_result(filename: str):
    path = video_mgr.get_result_path(filename)
    if not path:
        raise HTTPException(404, "File not found")
    return FileResponse(path, filename=filename)


@app.get("/", response_class=HTMLResponse)
def index():
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hailo YOLOv8 Detection</title>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { font-family:-apple-system,sans-serif; background:#1a1a2e; color:#eee; padding:16px; }
h1 { font-size:1.4rem; margin-bottom:12px; color:#4fc3f7; }
.container { max-width:960px; margin:0 auto; }
.stream-box { background:#000; border-radius:8px; overflow:hidden; margin-bottom:16px; }
.stream-box img { width:100%; display:block; }
.controls { display:flex; gap:12px; margin-bottom:16px; flex-wrap:wrap; }
.controls label { font-size:0.85rem; color:#aaa; }
.controls input { width:80px; padding:4px; border-radius:4px; border:1px solid #444; background:#222; color:#eee; }
.btn { padding:8px 16px; border:none; border-radius:4px; background:#4fc3f7; color:#111; cursor:pointer; font-weight:bold; }
.btn:hover { background:#81d4fa; }
.upload-section { background:#16213e; border-radius:8px; padding:16px; margin-bottom:16px; }
.upload-section h2 { font-size:1rem; margin-bottom:8px; color:#4fc3f7; }
.result { background:#0d1b2a; border-radius:4px; padding:12px; margin-top:8px; font-family:monospace; font-size:0.85rem; max-height:300px; overflow-y:auto; white-space:pre-wrap; }
.status { font-size:0.85rem; color:#aaa; margin-bottom:8px; }
</style>
</head>
<body>
<div class="container">
  <h1>Hailo YOLOv8 Detection</h1>
  <p class="status" id="status">Loading...</p>
  <div class="stream-box">
    <img src="/api/video_feed" alt="Live Stream" onerror="this.alt='Stream unavailable - no camera'">
  </div>
  <div class="controls">
    <div><label>Confidence</label><br><input type="number" id="conf" value="0.5" min="0" max="1" step="0.05"></div>
    <div><label>IoU</label><br><input type="number" id="iou" value="0.45" min="0" max="1" step="0.05"></div>
    <button class="btn" onclick="updateConfig()">Apply</button>
  </div>
  <div class="upload-section">
    <h2>Image Detection</h2>
    <input type="file" id="imgFile" accept="image/*">
    <button class="btn" onclick="detectImage()">Detect</button>
    <div class="result" id="imgResult"></div>
  </div>
  <div class="upload-section">
    <h2>Video Analysis</h2>
    <input type="file" id="vidFile" accept="video/*">
    <button class="btn" onclick="uploadVideo()">Upload</button>
    <button class="btn" onclick="analyzeVideo()">Analyze</button>
    <div class="result" id="vidResult"></div>
  </div>
</div>
<script>
fetch('/health').then(r=>r.json()).then(d=>{
  document.getElementById('status').textContent=
    `Hailo: ${d.hailo_available?'OK':'N/A'} | Detector: ${d.detector_loaded?'OK':'N/A'} | Camera: ${d.camera_running?'OK':'N/A'}`;
});
function updateConfig(){
  fetch('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({confidence:parseFloat(document.getElementById('conf').value),iou_threshold:parseFloat(document.getElementById('iou').value)})
  }).then(r=>r.json()).then(d=>alert('Config updated'));
}
function detectImage(){
  const f=document.getElementById('imgFile').files[0];
  if(!f)return alert('Select an image');
  const fd=new FormData();fd.append('file',f);
  fetch('/api/detect',{method:'POST',body:fd}).then(r=>r.json()).then(d=>{
    document.getElementById('imgResult').textContent=JSON.stringify(d,null,2);
  });
}
let uploadedVideo='';
function uploadVideo(){
  const f=document.getElementById('vidFile').files[0];
  if(!f)return alert('Select a video');
  const fd=new FormData();fd.append('file',f);
  fetch('/api/video/upload',{method:'POST',body:fd}).then(r=>r.json()).then(d=>{
    uploadedVideo=d.filename;
    document.getElementById('vidResult').textContent='Uploaded: '+d.filename;
  });
}
function analyzeVideo(){
  if(!uploadedVideo)return alert('Upload a video first');
  fetch('/api/video/analyze',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({filename:uploadedVideo})
  }).then(r=>r.json()).then(d=>{
    document.getElementById('vidResult').textContent='Job started: '+d.job_id;
    pollStatus(d.job_id);
  });
}
function pollStatus(jid){
  const iv=setInterval(()=>{
    fetch('/api/video/status?job_id='+jid).then(r=>r.json()).then(d=>{
      document.getElementById('vidResult').textContent=JSON.stringify(d,null,2);
      if(d.status==='complete'||d.status==='failed')clearInterval(iv);
    });
  },2000);
}
</script>
</body>
</html>"""
