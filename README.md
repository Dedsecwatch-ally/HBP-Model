# Action Recognition & Prediction System

A comprehensive end-to-end system for video action recognition, next-action prediction, and multi-modal real-time inference.

## 🚀 Features
- **Action Classification**: Identifies the current action being performed in a video clip.
- **Next-Action Prediction**: Predicts the likely next action based on temporal context.
- **Real-time Inference**:
    - **Behavior**: Uses a 3D CNN (R3D) + LSTM architecture.
    - **Pose/Hand**: Integrated YOLOv8 Pose estimation.
    - **Emotion**: Real-time facial expression analysis.
- **Interactive Interfaces**:
    - **Streamlit Frontend**: For easy video file analysis.
    - **REST API**: FastAPI backend for model serving.
    - **Live Demo**: Local webcam tool for real-time visualization.

## 🛠️ Setup

### Prerequisites
- Python 3.10+ (Tested on 3.14)
- macOS (M-series recommended) or Linux
- Webcam (for real-time demo)

### Installation
1. **Clone the repository** (if applicable) or navigate to the project root.
2. **Create a Virtual Environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: This project uses `opencv-python-headless` and `ultralytics` for robust compatibility.*

## 🏃 Usage

### 1. Real-time Webcam Demo
The coolest feature! Runs all models live on your webcam feed.
```bash
.venv/bin/python tools/realtime_demo.py
```
*Controls: Press `q` to quit.*

### 2. Training
Train the model on your own data or the included dummy dataset.
```bash
# Generate dummy data first
.venv/bin/python tools/create_dummy_data.py

# Run training
.venv/bin/python training/train.py \
  --data_root data_dummy \
  --train_meta data_dummy/train.csv \
  --val_meta data_dummy/val.csv \
  --epochs 5 \
  --batch_size 4
```

### 3. API & Web Interface
Launch the backend and frontend services:

**Backend (FastAPI)**:
```bash
.venv/bin/uvicorn api.infer_server:app --port 8000 --reload
```

**Frontend (Streamlit)**:
```bash
.venv/bin/streamlit run frontend/app.py
```
Visit `http://localhost:8501` to use the web interface.

## 📂 Project Structure
- `api/`: FastAPI server (`infer_server.py`)
- `data/`: Dataset loading (`dataset.py`) and transforms
- `frontend/`: Streamlit web app (`app.py`)
- `models/`: PyTorch model definitions (`system.py`, `backbone.py`)
- `tools/`: Utility scripts (`realtime_demo.py`, `create_dummy_data.py`)
- `training/`: Training loop (`train.py`)

## 🤖 Models
- **Backbone**: Modified R3D_18 (3D ResNet)
- **Pose**: YOLOv8n-Pose
- **Emotion**: Haar Cascade / CNN

---
*Built with PyTorch, FastAPI, Streamlit, and OpenCV.*
