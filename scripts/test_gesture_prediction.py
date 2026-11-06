
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Load your existing CNN model and gesture labels
MODEL_PATH = "gesture_model_gray.keras"
CLASSES_PATH = "data/classes.npy"
SEGMENTATION_PATH = "models/selfie_multiclass_256x256.tflite"

model = tf.keras.models.load_model(MODEL_PATH)
classes = np.load(CLASSES_PATH, allow_pickle=True)

# Load the segmentation model
options = vision.ImageSegmenterOptions(
    base_options=python.BaseOptions(
        model_asset_path=SEGMENTATION_PATH
    ),
    running_mode=vision.RunningMode.IMAGE,
    output_category_mask=True
)

segmenter = vision.ImageSegmenter.create_from_options(options)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam.")
    segmenter.close()
    raise SystemExit

print("Gesture prediction started. Press Q to quit.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # Segment the foreground
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )
        result = segmenter.segment(mp_image)

        mask = result.category_mask.numpy_view()
        mask = cv2.resize(
            mask.astype(np.uint8),
            (frame.shape[1], frame.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

        foreground = (mask > 0).astype(np.uint8)
        output = frame * foreground[:, :, None]

        # Prepare image for the CNN
        gray = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)

        # Crop around the foreground pixels
        points = cv2.findNonZero(foreground)
        if points is not None:
            x, y, w, h = cv2.boundingRect(points)

            # Add padding around the crop
            pad = int(max(w, h) * 0.15)
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(gray.shape[1], x + w + pad)
            y2 = min(gray.shape[0], y + h + pad)

            crop = gray[y1:y2, x1:x2]

            # Make a square image
            ch, cw = crop.shape
            side = max(ch, cw)
            square = np.zeros((side, side), dtype=np.uint8)

            oy = (side - ch) // 2
            ox = (side - cw) // 2
            square[oy:oy + ch, ox:ox + cw] = crop

            # Resize and normalize as during training
            resized = cv2.resize(
                square, (64, 64),
                interpolation=cv2.INTER_AREA
            )
            model_input = resized.astype("float32") / 255.0
            model_input = model_input[np.newaxis, :, :, np.newaxis]

            # Predict gesture
            predictions = model.predict(model_input, verbose=0)[0]
            best_idx = int(np.argmax(predictions))
            gesture = str(classes[best_idx])
            confidence = float(predictions[best_idx]) * 100

            cv2.putText(
                frame,
                f"Gesture: {gesture}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )
            cv2.putText(
                frame,
                f"Confidence: {confidence:.1f}%",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 255), 2
            )

            cv2.imshow("CNN Input", resized)

        cv2.imshow("Gesture Prediction", frame)
        cv2.imshow("Background Removed", output)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    segmenter.close()

print("Gesture prediction stopped.")