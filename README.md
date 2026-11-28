# 🛡️ CrowdSuraksha
### AI-Powered Crowd Monitoring and Stampede Risk Awareness System

CrowdSuraksha is an AI-powered crowd monitoring application designed to help monitor large gatherings using Computer Vision and Deep Learning. It uses the YOLOv8 object detection model to identify people in video footage, estimate crowd size, and classify crowd levels based on predefined thresholds.

The project aims to support crowd monitoring at public gatherings, religious festivals, concerts, college events, and other crowded locations.

## 🎯 Problem Statement

India has a large population, and public gatherings can attract thousands of people at the same location. Monitoring such crowds manually is difficult, time-consuming, and prone to human error.

Poor crowd management can increase the risk of overcrowding and dangerous situations.

CrowdSuraksha aims to make crowd monitoring easier by using AI-based video analysis to detect people, estimate crowd size, and display crowd-level indicators.

## ✨ Features

- **Person Detection:** Detects people in uploaded videos using YOLOv8.
- **Crowd Counting:** Estimates the number of visible people in each video frame.
- **Crowd Classification:** Classifies crowd levels into LOW, MEDIUM, and HIGH.
- **Visual Detection:** Displays bounding boxes around detected people.
- **Interactive Dashboard:** Provides a simple interface using Streamlit.
- **Adjustable Thresholds:** Allows users to configure crowd-count limits.
- **Confidence Control:** Allows adjustment of the AI detection confidence threshold.
- **Video Analysis:** Processes uploaded video files and displays detection results.

## 🧠 Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLOv8 | AI-based person detection |
| OpenCV | Video and image processing |
| Streamlit | Interactive web dashboard |
| NumPy | Numerical and image operations |
| Ultralytics | YOLO model implementation |

## ⚙️ How It Works

1. **Video Upload:** The user uploads a crowd video.
2. **Frame Extraction:** OpenCV reads the video frame by frame.
3. **Person Detection:** YOLOv8 identifies people in each frame.
4. **Crowd Counting:** The application counts valid person detections.
5. **Crowd Classification:** Python conditional logic classifies the crowd.
6. **Result Visualization:** Streamlit displays the processed video, people count, and crowd status.

## 📊 Crowd Classification

CrowdSuraksha uses configurable thresholds to classify the detected crowd.

| Crowd Level | People Count | Indicator |
|---|---:|---|
| LOW | 0–10 | 🟢 Green |
| MEDIUM | 11–49 | 🟡 Yellow |
| HIGH | 50 or more | 🔴 Red |

*Note: These are default prototype thresholds, not officially validated crowd-safety limits.*

## 📁 Project Structure

```text
CrowdSuraksha/
│
├── app.py
├── detector.py
├── yolov8s.pt
├── requirements.txt
├── README.md
│
└── .venv/
```

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

```bash
cd CrowdSuraksha
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

**Windows:**

```powershell
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## 🤖 AI Model

CrowdSuraksha uses the pretrained **YOLOv8s (You Only Look Once)** model provided by Ultralytics.

The model is used to detect people in video frames and generate bounding boxes with confidence scores.

The application filters person detections using the person class from the COCO dataset.

The baseline project uses pretrained weights and does not require custom model training.

## 🔮 Future Enhancements

- Live CCTV camera integration.
- Real-time crowd monitoring.
- Crowd density estimation.
- Person tracking across video frames.
- Movement pattern analysis.
- Early warning mechanisms for potentially dangerous crowd conditions.
- Multi-camera crowd monitoring.

## ⚠️ Limitations

- Currently supports uploaded video files rather than direct live CCTV feeds.
- Counts detections per frame, not unique individuals.
- Detection accuracy can be affected by lighting, camera angles, and overlapping people.
- Crowd classification is based on configurable numerical thresholds.
- The current prototype does not predict stampedes or guarantee public safety.

## 🎓 Project Information

**Project Name:** CrowdSuraksha

**Domain:** Artificial Intelligence and Computer Vision

**Project Type:** Academic Mini Project

**Primary Objective:** AI-assisted crowd monitoring and crowd-level estimation.

## 👨‍💻 Acknowledgements

This project is based on an educational crowd-monitoring prototype and uses the open-source Ultralytics YOLO framework.

---