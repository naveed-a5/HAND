# Hand Gesture Recognition Using MediaPipe and CNN

## Project Overview
A real-time hand gesture recognition system using MediaPipe for hand detection and a Convolutional Neural Network (CNN) for gesture classification through a webcam.

## Technologies Used
- Python
- OpenCV
- MediaPipe
- TensorFlow / Keras
- NumPy

## Features
- Real-time hand detection
- CNN-based gesture classification
- Webcam-based recognition
- Custom webcam dataset collection
- Model training and evaluation

## Supported Gestures
1. Palm
2. L
3. Fist
4. Fist Moved
5. Thumb
6. Index
7. OK
8. Palm Moved
9. C
10. Down

## Project Structure
- `src/` – Main recognition program
- `models/` – MediaPipe hand landmark model
- `data/` – Supporting class labels
- `scripts/` – Training and evaluation scripts
- `gesture_model_final.keras` – Trained CNN model
- `requirements.txt` – Python dependencies

## Installation

```bash
pip install -r requirements.txt
```

## Run the Project

```bash
python src/webcam_mediapipe.py
```

## Note
The original dataset and large intermediate training files are not included in this repository.

Make sure while using the cam your laptop will be in 90 degree, straight to your hand , for better results.