# Sports Person Tracking & Analytics – Full Web Application

Production-grade multi-object player tracking and analytics system with a **Flask REST API**, **SQLite job persistence**, and a **modern dark-theme HTML5/CSS3/JavaScript web dashboard**, powered by **Ultralytics YOLO11**, **ByteTrack two-stage association**, **ResNet50 Re-ID**, **ORB Camera Motion Compensation (CMC)**, and **KMeans Jersey Team Clustering**.

Supports video uploads (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`) in the web dashboard as well as CLI execution on video files, webcams, RTSP/HTTP streams, image folders, and YouTube URLs across cricket, football/soccer, basketball, tennis, kabaddi, and general sports.

---

## Technologies Used

- **Backend**: Python, Flask, SQLite (`database/jobs.db`), `imageio-ffmpeg` (browser-compatible H.264 MP4 encoding)
- **Frontend**: HTML5, CSS3, Vanilla JavaScript (HiDPI Canvas charts, drag-and-drop upload, live polling)
- **AI / Computer Vision Engine**:
  - Ultralytics YOLO11 / YOLOv8 (`tracker/detector.py`)
  - ByteTrack-style two-stage association + Hungarian algorithm (`tracker/tracker.py`, `tracker/matcher.py`)
  - ResNet50 2048-d L2-normalised Re-Identification (`tracker/reid.py`)
  - 8-state Kalman Filter + ORB/ECC Camera Motion Compensation (`tracker/kalman.py`, `tracker/camera_motion.py`)
  - KMeans torso colour clustering in LAB/HSV (`tracker/team_classifier.py`)
  - Distance, smoothed speed, and spatial heatmaps (`tracker/analytics.py`)
  - OpenCV, NumPy, SciPy, Pandas, Scikit-learn, Matplotlib, PyYAML

---

## Architecture

```text
sports_tracker/
├── web_app.py                  # Flask web application entry point (http://127.0.0.1:5000)
├── main.py                     # CLI entry point (preserved & integrated)
├── app.py                      # Optional Streamlit UI (preserved)
├── config.yaml                 # Tracker configuration
├── backend/
│   ├── app.py                  # Flask REST API, range video streaming, secure downloads
│   ├── config.py               # Runtime paths, allowed formats, CUDA/CPU capability probe
│   ├── job_manager.py          # Background worker thread, job queue, safe cancellation
│   ├── pipeline_runner.py      # Bridges jobs to main.run_tracking() + H.264 transcoding
│   └── validators.py           # File/codec inspection, parameter & path-traversal checks
├── database/
│   └── db.py                   # Thread-safe SQLite job persistence (database/jobs.db)
├── frontend/
│   └── index.html              # Responsive dark-theme analytics dashboard SPA
├── static/
│   ├── css/styles.css          # Dark dashboard styling
│   └── js/app.js               # Upload, live polling, Canvas charts, results & downloads
├── tracker/                    # Core detection, Re-ID, Kalman, CMC, matching & analytics
├── utils/                      # Video I/O, visualization, CSV/MOT/JSON export
├── scripts/                    # MOT evaluation & Re-ID fine-tuning
├── tests/                      # Pytest suite (unit + full web API integration tests)
├── uploads/                    # Per-job uploaded source videos
└── outputs/                    # Per-job tracking outputs (annotated.mp4, CSV, JSON, heatmaps)
```

---

## Installation Instructions

### Local Virtual Environment (Python 3.10+)

```bash
cd sports_tracker
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

---

## Starting the Web Application

### Backend & Frontend Startup

Flask serves both the REST API (`/api/...`) and the frontend web dashboard (`/`) from a single server:

```bash
cd sports_tracker
python web_app.py --host 127.0.0.1 --port 5000
```

Then open **http://127.0.0.1:5000** in your browser.

---

## Using the Web Dashboard

1. **Upload a Video**: Click **Upload Video** (or open **Upload & Configure**), drag-and-drop or browse an `.mp4`, `.avi`, `.mov`, `.mkv`, or `.webm` clip. The backend validates the file with OpenCV and displays resolution, FPS, duration, and a video preview.
2. **Configure Tracking**:
   - Select a sport (`Cricket`, `Football / Soccer`, `Basketball`, `Tennis`, `Kabaddi`, or `General Sports`), which sets the pipeline `field_preset` metadata.
   - Choose YOLO model (`yolo11n/s/m/l/x.pt` or `yolov8n/s/m.pt`), device (`Auto`, `CPU`, or `CUDA GPU` when available), Re-ID toggle, Camera Motion Compensation toggle, Team Colour Classification (`2` or `3` clusters), confidence threshold, frame skip, resize width, and optional max frames.
3. **Process & Monitor**: Click **Start Processing**. The **Processing Monitor** shows live status, progress bar, frames processed, processing FPS, active tracks, and unique IDs, with a **Cancel Processing** button.
4. **View Results & Download**: Inspect the H.264 annotated video player, Canvas telemetry charts (active players over time, distance, avg/max speed), searchable per-player statistics table, and spatial heatmaps. Use the **Download Center** to download `annotated.mp4`, `tracks.csv`, `tracks_mot.txt`, `stats.json`, and `heatmap_*.png`.

---

## CLI Usage (Preserved)

```bash
# Local video with live preview and saved outputs
python main.py --source video/15304812_1080_1920_60fps.mp4 --model yolo11m.pt --field-preset cricket --save

# Real-time webcam tracking
python main.py --source 0 --model yolo11n.pt

# YouTube match footage with 2-team jersey clustering
python main.py --source "https://youtube.com/watch?v=XXXX" --teams 2

# RTSP camera feed on CUDA
python main.py --source rtsp://192.168.1.50:554/stream --device cuda
```

---

## REST API Documentation

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the frontend dashboard (`frontend/index.html`) |
| `GET` | `/api/health` | Health status and hardware capabilities (`cuda_available`, supported models/formats) |
| `GET` | `/api/jobs` | Lists persisted jobs from SQLite and aggregate dashboard stats |
| `POST` | `/api/upload` | Multipart upload (`video` field); validates format & decodability, returns `job_id` |
| `GET` | `/api/upload/<job_id>/preview` | HTTP Range-enabled preview stream for uploaded source video |
| `POST` | `/api/process` | Validates `{job_id, sport, settings}` and queues real background AI tracking |
| `GET` | `/api/status/<job_id>` | Returns current job status, progress percentage, frames processed, and FPS |
| `POST` | `/api/jobs/<job_id>/cancel` | Requests safe cancellation of a queued or running job |
| `DELETE` | `/api/jobs/<job_id>` | Cancels if active, deletes uploaded/output folders, and removes DB row |
| `GET` | `/api/results/<job_id>` | Returns `stats.json`, timeline chart points, team breakdown, and artifact URLs |
| `GET` | `/api/video/<job_id>` | HTTP Range (`206 Partial Content`) stream for `annotated.mp4` |
| `GET` | `/api/heatmap/<job_id>/<filename>` | Serves generated `heatmap_*.png` images |
| `GET` | `/api/download/<job_id>/<filename>` | Downloads authorized job outputs (`annotated.mp4`, `tracks.csv`, `tracks_mot.txt`, `stats.json`, `heatmap_*.png`) |

---

## Running Tests

```bash
cd sports_tracker
pytest tests -v
```

---

## Troubleshooting

- **Video plays in OpenCV but not in browser**: Ensure `imageio-ffmpeg` is installed (`pip install imageio-ffmpeg`) so `pipeline_runner.py` transcodes `annotated.mp4` to H.264 (`libx264`, `yuv420p`, `faststart`).
- **Slow CPU processing**: Use `yolo11n.pt` or `yolo11s.pt`, set `Resize Width` to `640 px`, enable `Frame Skip` (`2` or `3`), or set `Max Frames` for quick previews.
- **CUDA option disabled in UI**: `torch.cuda.is_available()` returned `False` on the host (e.g. CPU-only PyTorch installed). Install a CUDA-enabled PyTorch build for GPU acceleration.
- **413 Payload Too Large**: Default max upload size is `500 MB` in `backend/config.py` (`MAX_UPLOAD_BYTES`).
