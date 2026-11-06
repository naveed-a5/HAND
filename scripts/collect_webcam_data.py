import cv2
import os
import sys
import time
import mediapipe as mp

# Import the same crop function used by your webcam project
sys.path.append("src")
from webcam_mediapipe import create_hand_crop

# Dataset folder
SAVE_DIR = "webcam_dataset"

# Gesture labels (same order as your model)
GESTURES = {
    "0": "01_palm",
    "1": "02_l",
    "2": "03_fist",
    "3": "04_fist_moved",
    "4": "05_thumb",
    "5": "06_index",
    "6": "07_ok",
    "7": "08_palm_moved",
    "8": "09_c",
    "9": "10_down",
}

os.makedirs(SAVE_DIR, exist_ok=True)

# MediaPipe HandLandmarker setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    raise SystemExit

print("\nWEBCAM DATA COLLECTOR")
print("--------------------")
print("Press 0-9 to select a gesture class.")
print("Press SPACE to save one image.")
print("Press Q to quit.")
print("")

with HandLandmarker.create_from_options(options) as landmarker:
    selected_gesture = None
    saved_count = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()

        if not ret:
            print("ERROR: Could not read webcam frame.")
            break

        frame = cv2.flip(frame, 1)
        height, width, _ = frame.shape

        # MediaPipe requires RGB input
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int((time.time() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        hand_crop = None

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]

            hand_crop = create_hand_crop(
                frame, landmarks, width, height
            )

            if hand_crop is not None:
                cv2.imshow("Hand Crop (model input)", hand_crop)

        # Instructions on webcam window
        cv2.putText(
            frame,
            "Select class: 0-9 | SPACE: Save | Q: Quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        if selected_gesture is not None:
            folder = os.path.join(SAVE_DIR, selected_gesture)
            os.makedirs(folder, exist_ok=True)

            current_count = len([
                f for f in os.listdir(folder)
                if f.endswith(".png")
            ])

            cv2.putText(
                frame,
                f"Selected: {selected_gesture} | Saved: {current_count}",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )
        else:
            cv2.putText(
                frame,
                "No gesture class selected",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        cv2.imshow("Webcam Data Collector", frame)

        key = cv2.waitKey(1) & 0xFF

        # Select gesture class
        if chr(key) in GESTURES:
            selected_gesture = GESTURES[chr(key)]
            print(f"\nSelected class: {selected_gesture}")

        # Save one image when SPACE is pressed
        elif key == ord(" ") and hand_crop is not None:
            if selected_gesture is None:
                print("Select a class first by pressing 0-9.")
                continue

            folder = os.path.join(SAVE_DIR, selected_gesture)
            os.makedirs(folder, exist_ok=True)

            filename = os.path.join(
                folder,
                f"image_{int(time.time() * 1000)}.png"
            )

            cv2.imwrite(filename, hand_crop)
            saved_count += 1

            print(f"Saved: {filename}")

        # Quit
        elif key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()

print("\nData collection finished.")
print(f"Images saved during this session: {saved_count}")
