# CrowdSuraksha

**AI-powered crowd monitoring and safety analysis using YOLOv8 and Streamlit.**

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat&logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00C7B3?style=flat)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?style=flat&logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.61-FF4B4B?style=flat&logo=streamlit&logoColor=white)

**Live Demo:** [Open CrowdSuraksha →](https://crowdvision-ai.streamlit.app/)

---

## Overview

Monitoring crowded environments — concerts, campus events, public squares — is a growing challenge for safety and security teams. Estimating crowd density by eye is imprecise, and manual monitoring does not scale.

CrowdSuraksha is a practical student portfolio project that demonstrates how computer vision can help. Users upload a video, and the system:

- Detects every person in each frame using a pretrained YOLOv8 model
- Counts the number of people detected
- Classifies the crowd density as **LOW**, **MEDIUM**, or **HIGH** based on configurable thresholds
- Displays a safety status indicator (🟢 🟡 🔴)
- Shows the processed video with bounding boxes around detected people

The system is designed as a working prototype — not a production deployment — and is intended to showcase applied computer vision skills for a student AI/ML portfolio.

---

## Key Features

- **Video Upload** — Supports MP4, AVI, MOV, and MKV formats via the Streamlit interface
- **YOLOv8 Person Detection** — Uses a pretrained YOLOv8s model trained on the COCO dataset (class 0 = person) with inference at 1280×1280 resolution for improved small-person recall
- **Crowd Density Classification** — Automatically classifies each frame as LOW, MEDIUM, or HIGH based on user-configurable thresholds
- **Safety Status** — Visual indicator (🟢 LOW / 🟡 MEDIUM / 🔴 HIGH) for quick situational awareness
- **Admin Email Alerts** — Automatically sends SMTP email notifications (with an optional annotated frame snapshot and configurable cooldown) when crowd density is **MEDIUM** or **HIGH**
- **Configurable Confidence Threshold** — Adjust the detection confidence slider (0–1) to balance recall vs. false positives
- **Configurable Crowd Thresholds** — Set your own LOW and HIGH crowd-density thresholds
- **Bounding-Box Visualization** — Green rectangles with confidence scores drawn around detected people
- **Landscape, Portrait & 4K Support** — Frames are resized proportionally for display (never cropped, never distorted)
- **Latest Results First** — Detection history is displayed newest-at-top inside a fixed-height scrollable container
- **Processing Metrics** — Frame count, FPS, and total processing time shown upon completion

---

## Tech Stack

| Technology | Purpose |
|------------|---------|
| **Python 3.8+** | Application language |
| **Ultralytics YOLOv8** | Person detection (pretrained on COCO) |
| **OpenCV** | Video I/O, frame manipulation, bounding-box drawing |
| **Streamlit** | Web application framework, UI, and video display |
| **NumPy** | Array operations and image data handling |

---

## System Workflow

```
Video Upload → Frame Extraction → YOLOv8 Detection → People Count
→ Crowd Classification (LOW / MEDIUM / HIGH) → Safety Status
→ Annotated Frame Display → Metrics & Results History
```

1. User uploads a video through the Streamlit sidebar
2. The video is saved to a temporary location
3. The video processing loop reads frames sequentially using OpenCV
4. Each frame is passed to the YOLOv8s model for inference at 1280×1280 resolution
5. COCO class 0 (person) detections above the confidence threshold are kept
6. IoU-based NMS (threshold 0.45) removes duplicate detections while preserving overlapping people in dense crowds
7. A maximum of 300 detections per frame is allowed for crowded scenes
8. The person count is computed from valid detections
9. The count is compared against user-defined LOW and HIGH thresholds to determine crowd status
10. A safety alert (🟢/🟡/🔴) is assigned based on the crowd status
11. Bounding boxes are drawn on the frame
12. The frame is resized proportionally to fit the display area (capped at 960×600, never cropped)
13. The processed frame is displayed via Streamlit's image widget
14. The result (count, status, alert) is inserted at the top of a scrollable results history

---

## Project Structure

```
CROWDVISION-AI/
├── .gitignore           # Git exclusion rules
├── README.md            # Project documentation
├── app.py               # Main Streamlit application
├── detector.py          # YOLO detection module
├── email_alerts.py      # SMTP admin email alert module
├── requirements.txt     # Python dependencies
├── tests/               # Unit tests
└── yolov8s.pt           # Pretrained YOLOv8s model weights
```

---

## Installation

### Prerequisites

- Python 3.8 or later
- pip (Python package manager)

### Steps

```bash
# Clone the repository
git clone <repository-url>
cd CROWDVISION-AI

# Install the required packages
pip install -r requirements.txt

# Launch the application
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`.

---

## Usage

1. **Upload a video** — Click the file uploader in the left panel and select a video (MP4, AVI, MOV, or MKV)
2. **Adjust settings** (optional) — Use the sidebar controls:
   - **Confidence Threshold**: Lower values (e.g., 0.25) improve recall for small/distant people; higher values reduce false positives
   - **Low Threshold**: The people count below which the crowd is considered LOW (default: 10)
   - **High Threshold**: The people count above which the crowd is considered HIGH (default: 50)
   - **Admin Email Alerts**: Enabled by default for **MEDIUM** and **HIGH** crowd status with `siddharthmishra872185@gmail.com` pre-filled as the Admin Email. Configure SMTP credentials (e.g., Gmail App Password on `smtp.gmail.com:587`), adjust the alert cooldown (default: 60s), and click **Send Test Email** to verify delivery. You can also copy `.env.example` to `.env` (or configure `.streamlit/secrets.toml` under `[email]` or environment variables) with `CROWDSURAKSHA_ADMIN_EMAIL`, `CROWDSURAKSHA_SMTP_HOST`, `CROWDSURAKSHA_SMTP_PORT`, `CROWDSURAKSHA_SMTP_USER`, `CROWDSURAKSHA_SMTP_PASSWORD`, `CROWDSURAKSHA_SENDER_EMAIL`, and `CROWDSURAKSHA_ALERT_COOLDOWN`.
3. **Click "Start Analysis"** — The system begins processing the video frame by frame
4. **View the results**:
   - The processed video appears with green bounding boxes around detected people
   - A scrollable history panel shows each frame's detection result (newest at top)
   - The latest result is tagged with a "LATEST" badge
   - Processing progress is shown via a progress bar
   - A summary with total frames and processing speed is displayed after completion

---

## Example Use Cases

- **Event monitoring** — Estimate crowd size at concerts, festivals, or sporting events
- **Campus events** — Monitor student gathering areas during orientation, rallies, or protests
- **Public gatherings** — Analyze density in public squares, transit hubs, or retail spaces
- **Crowd-density analysis** — Understand how crowd distribution changes over time
- **Safety monitoring prototypes** — Serve as a foundation for alerting systems in crowd-safety research

---

## Limitations

This project is a portfolio prototype and has the following limitations:

- **Frame-level detection, not tracking** — People are detected independently in each frame. The same person counted across multiple frames is counted again. Persistent person tracking is not implemented.
- **Detection quality varies with input** — Accuracy depends on video resolution, camera angle, lighting conditions, occlusions, and crowd density. Very small or heavily obscured people may not be detected.
- **Processing speed is hardware-dependent** — YOLOv8s at 1280×1280 resolution requires a capable CPU or GPU. Processing may be slower on older machines. The application processes uploaded videos offline rather than in real time.
- **No multi-camera support** — The system processes a single uploaded video. Multi-camera infrastructure is not supported.
- **Not production-ready** — The application is a student project intended to demonstrate AI/ML skills. It has not been hardened for production deployment.

---

## Future Improvements

- **Real-time CCTV / webcam support** — Process live video streams instead of pre-recorded files
- **Person tracking** — Add persistent tracking (e.g., ByteTrack, DeepSORT) to count unique individuals across frames
- **Crowd heatmaps** — Visualise spatial crowd density with overlay heatmaps
- **Automated alerts** — Send notifications (email, Slack, SMS) when crowd thresholds are exceeded
- **Historical analytics dashboard** — Store and chart crowd counts over time with time-series data
- **Edge / cloud deployment** — Package for lightweight edge devices (NVIDIA Jetson, Raspberry Pi) or cloud platforms

---

## Testing

The following tests were performed to verify application correctness:

- **Syntax check**: All Python files pass `py_compile`
- **Import check**: All modules import correctly
- **Streamlit launch**: Application starts and returns HTTP 200
- **Video processing**: Upload, frame extraction, detection, bounding-box drawing, and display cycle completes without errors
- **Multiple video orientations**: Landscape (1920×1080), portrait (1080×1920), and 4K (3840×2160) videos are scaled proportionally without cropping
- **Detection pipeline**: YOLOv8s correctly loads and produces detection counts from actual model inference (not hard-coded)
- **Crowd classification**: LOW / MEDIUM / HIGH logic works for a range of detection counts

---

## Deployment

A live demo is available on Streamlit Community Cloud:

**[Open CrowdSuraksha →](https://crowdvision-ai.streamlit.app/)**

---

## License

This project is for educational and portfolio purposes. It is not licensed for production or commercial use.

---

*Built with Python, YOLOv8, OpenCV, and Streamlit.*