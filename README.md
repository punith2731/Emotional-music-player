
# Emotion Based YouTube Music Player

This project detects your facial emotion using your webcam and automatically plays music from a matching YouTube playlist.

## Setup Instructions

1. Create Virtual Environment:
```
python -m venv venv
```

2. Activate Virtual Environment:
```
venv\Scripts\activate   (Windows)
source venv/bin/activate  (Mac/Linux)
```

3. Install Dependencies:
```
pip install opencv-python onnxruntime numpy
```

4. Download Emotion Model (emotion.onnx):
Download from:
https://huggingface.co/spaces/onnx/models/resolve/main/emotion-ferplus-8.onnx

Place `emotion.onnx` in the project folder next to `app_spotify.py`.

5. Run Application:
```
python app_spotify.py
```

## How it Works
- Webcam captures your face
- AI model detects your emotion
- A YouTube playlist matching your emotion opens automatically

Enjoy 🎶
