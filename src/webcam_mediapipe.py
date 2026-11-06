import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import time

from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# 1. PATHS
# ============================================================

MODEL_PATH = "gesture_model_final.keras"
CLASS_PATH = "data/subject_test_classes.npy"
HAND_MODEL_PATH = "models/hand_landmarker.task"


# ============================================================
# 2. SETTINGS
# ============================================================

IMAGE_SIZE = 64

# Extra space around detected hand
PADDING = 45

# CNN prediction frequency
PREDICTION_INTERVAL = 3

# Minimum confidence for accepting a raw prediction
CONFIDENCE_THRESHOLD = 0.60

# Number of recent predictions stored
HISTORY_SIZE = 15

# Minimum votes required before changing displayed gesture
MIN_VOTES = 8


# ============================================================
# 3. LOAD CNN MODEL
# ============================================================

print("Loading grayscale CNN model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

class_names = np.load(
    CLASS_PATH,
    allow_pickle=True
)

print("CNN input shape:", model.input_shape)
print("Classes:", class_names)


# ============================================================
# 4. LOAD MEDIAPIPE HAND LANDMARKER
# ============================================================

print("Loading MediaPipe Hand Landmarker...")

base_options = python.BaseOptions(
    model_asset_path=HAND_MODEL_PATH
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = vision.HandLandmarker.create_from_options(
    options
)


# ============================================================
# 5. OPEN WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Cannot open webcam.")

    detector.close()

    raise SystemExit


print("Webcam started.")
print("Press Q to quit.")


# ============================================================
# 6. VARIABLES
# ============================================================

prediction_counter = 0

prediction_history = deque(
    maxlen=HISTORY_SIZE
)

# Stable prediction displayed in green
stable_gesture = "Unknown"

stable_confidence = 0.0

# Latest raw CNN prediction
raw_gesture = "Unknown"

raw_confidence = 0.0

# Latest CNN input
cnn_input = None

# FPS
previous_time = time.time()

# MediaPipe VIDEO timestamp
frame_timestamp = 0


# ============================================================
# 7. CREATE HAND CROP
# ============================================================

def create_hand_crop(
    frame,
    landmarks,
    width,
    height
):

    """
    Creates a square image around the detected hand.

    The crop is padded so fingers are less likely to be cut.
    Areas outside the webcam frame remain black.
    """

    # --------------------------------------------------------
    # Convert normalized landmarks to pixels
    # --------------------------------------------------------

    x_coordinates = [
        int(point.x * width)
        for point in landmarks
    ]

    y_coordinates = [
        int(point.y * height)
        for point in landmarks
    ]


    # --------------------------------------------------------
    # Find hand boundaries
    # --------------------------------------------------------

    x_min = min(x_coordinates) - PADDING
    x_max = max(x_coordinates) + PADDING

    y_min = min(y_coordinates) - PADDING
    y_max = max(y_coordinates) + PADDING


    # --------------------------------------------------------
    # Calculate square size
    # --------------------------------------------------------

    box_width = x_max - x_min
    box_height = y_max - y_min

    box_size = max(
        box_width,
        box_height
    )


    # --------------------------------------------------------
    # Center of hand
    # --------------------------------------------------------

    center_x = (
        x_min + x_max
    ) // 2

    center_y = (
        y_min + y_max
    ) // 2


    # --------------------------------------------------------
    # Square boundaries
    # --------------------------------------------------------

    square_x_min = (
        center_x - box_size // 2
    )

    square_y_min = (
        center_y - box_size // 2
    )

    square_x_max = (
        square_x_min + box_size
    )

    square_y_max = (
        square_y_min + box_size
    )


    # --------------------------------------------------------
    # Create black square
    # --------------------------------------------------------

    hand_crop = np.zeros(
        (
            box_size,
            box_size,
            3
        ),
        dtype=np.uint8
    )


    # --------------------------------------------------------
    # Source coordinates
    # --------------------------------------------------------

    src_x_min = max(
        0,
        square_x_min
    )

    src_y_min = max(
        0,
        square_y_min
    )

    src_x_max = min(
        width,
        square_x_max
    )

    src_y_max = min(
        height,
        square_y_max
    )


    # --------------------------------------------------------
    # Destination coordinates
    # --------------------------------------------------------

    dst_x_min = (
        src_x_min - square_x_min
    )

    dst_y_min = (
        src_y_min - square_y_min
    )

    dst_x_max = (
        dst_x_min
        +
        (src_x_max - src_x_min)
    )

    dst_y_max = (
        dst_y_min
        +
        (src_y_max - src_y_min)
    )


    # --------------------------------------------------------
    # Copy webcam pixels into black canvas
    # --------------------------------------------------------

    if (
        src_x_max > src_x_min
        and
        src_y_max > src_y_min
    ):

        hand_crop[
            dst_y_min:dst_y_max,
            dst_x_min:dst_x_max
        ] = frame[
            src_y_min:src_y_max,
            src_x_min:src_x_max
        ]


    return hand_crop


# ============================================================
# 8. PREPARE CNN INPUT
# ============================================================


def prepare_cnn_input(hand_crop):
    # Convert to grayscale
    image = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2GRAY)

    # Resize to the model's expected input size
    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    # Normalize pixel values
    image = image.astype(np.float32) / 255.0

    # Add channel and batch dimensions
    image = np.expand_dims(image, axis=-1)
    image = np.expand_dims(image, axis=0)

    return image



# ============================================================
# 9. MAIN LOOP
# ============================================================

try:

    while True:

        # ====================================================
        # READ FRAME
        # ====================================================

        ret, frame = cap.read()

        if not ret:

            print(
                "ERROR: Cannot read webcam frame."
            )

            break


        # ====================================================
        # MIRROR WEBCAM
        # ====================================================

        frame = cv2.flip(
            frame,
            1
        )


        # ====================================================
        # FRAME SIZE
        # ====================================================

        height, width, _ = frame.shape
        clean_frame = frame.copy()

        # ====================================================
        # BGR -> RGB
        # ====================================================

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        # ====================================================
        # CREATE MEDIAPIPE IMAGE
        # ====================================================

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )


        # ====================================================
        # TIMESTAMP
        # ====================================================

        frame_timestamp += 33


        # ====================================================
        # DETECT HAND
        # ====================================================

        results = detector.detect_for_video(
            mp_image,
            frame_timestamp
        )


        # ====================================================
        # HAND DETECTED
        # ====================================================

        if results.hand_landmarks:

            landmarks = results.hand_landmarks[0]


            # =================================================
            # DRAW 21 LANDMARKS
            # =================================================

            for point in landmarks:

                px = int(
                    point.x * width
                )

                py = int(
                    point.y * height
                )

                cv2.circle(
                    frame,
                    (px, py),
                    4,
                    (0, 255, 255),
                    -1
                )


            # =================================================
            # CREATE HAND CROP
            # =================================================

            hand_crop = create_hand_crop(
                clean_frame,
                landmarks,
                width,
                height
          )

            # =================================================
            # PREPARE CNN INPUT
            # =================================================

            cnn_input = prepare_cnn_input(
                hand_crop
            )


            # =================================================
            # CNN PREDICTION COUNTER
            # =================================================

            prediction_counter += 1


            if (
                prediction_counter
                % PREDICTION_INTERVAL
                == 0
            ):

                # =============================================
                # MODEL PREDICTION
                # =============================================

                predictions = model.predict(
                    cnn_input,
                    verbose=0
                )[0]


                # =============================================
                # GET TOP PREDICTION
                # =============================================

                predicted_index = int(
                    np.argmax(predictions)
                )

                confidence = float(
                    predictions[
                        predicted_index
                    ]
                )


                raw_confidence = confidence

                raw_gesture = str(
                    class_names[
                        predicted_index
                    ]
                )
                top_indices = np.argsort(predictions)[-3:][::-1]
                print("\nTop 3 predictions:")
                for i in top_indices:
                    print(f"{class_names[i]}: {predictions[i] * 100:.2f}%")


                # =============================================
                # CONFIDENCE FILTER
                # =============================================

                if (
                    confidence
                    >=
                    CONFIDENCE_THRESHOLD
                ):

                    # Add prediction to history
                    prediction_history.append(
                        predicted_index
                    )


                    # =========================================
                    # COUNT VOTES
                    # =========================================

                    counts = np.bincount(
                        prediction_history,
                        minlength=len(
                            class_names
                        )
                    )


                    stable_index = int(
                        np.argmax(counts)
                    )


                    stable_votes = int(
                        counts[
                            stable_index
                        ]
                    )


                    # =========================================
                    # UPDATE ONLY AFTER ENOUGH AGREEMENT
                    # =========================================

                    if (
                        stable_votes
                        >=
                        MIN_VOTES
                    ):

                        stable_gesture = str(
                            class_names[
                                stable_index
                            ]
                        )

                        stable_confidence = (
                            stable_votes
                            /
                            len(
                                prediction_history
                            )
                        )


                else:

                    raw_gesture = "Unknown"


        # ====================================================
        # NO HAND DETECTED
        # ====================================================

        else:

            stable_gesture = "No Hand"

            stable_confidence = 0.0

            raw_gesture = "No Hand"

            raw_confidence = 0.0

            prediction_history.clear()

            # Important:
            # Keep cnn_input as None when no hand exists.
            cnn_input = None


            cv2.putText(
                frame,
                "No Hand Detected",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )


        # ====================================================
        # DISPLAY STABLE GESTURE
        # ====================================================

        if results.hand_landmarks:

            display_text = (
                f"{stable_gesture} "
                f"({stable_confidence * 100:.0f}%)"
            )

            cv2.putText(
                frame,
                display_text,
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )


            # =================================================
            # DISPLAY RAW PREDICTION
            # =================================================

            raw_text = (
                f"Raw: {raw_gesture} "
                f"({raw_confidence * 100:.0f}%)"
            )

            cv2.putText(
                frame,
                raw_text,
                (30, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2
            )


        # ====================================================
        # FPS
        # ====================================================

        current_time = time.time()

        elapsed = (
            current_time
            -
            previous_time
        )

        if elapsed > 0:

            fps = 1.0 / elapsed

        else:

            fps = 0.0

        previous_time = current_time


        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (30, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )


        # ====================================================
        # SHOW WEBCAM
        # ====================================================

        cv2.imshow(
            "Hand Gesture Recognition",
            frame
        )


        # ====================================================
        # SHOW CNN INPUT
        # ====================================================

        if cnn_input is not None:

            cnn_display = (
                cnn_input[
                    0,
                    :,
                    :,
                    0
                ]
                *
                255
            ).astype(
                np.uint8
            )


            # Enlarge 64x64 -> 320x320
            cnn_display = cv2.resize(
                cnn_display,
                (320, 320),
                interpolation=cv2.INTER_NEAREST
            )

        else:

            # Black image when no hand is detected
            cnn_display = np.zeros(
                (320, 320),
                dtype=np.uint8
            )


        cv2.imshow(
            "CNN Input - 64x64 Grayscale",
            cnn_display
        )


        # ====================================================
        # QUIT
        # ====================================================

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            break


# ============================================================
# 10. CLEANUP
# ============================================================

finally:

    cap.release()

    cv2.destroyAllWindows()

    detector.close()

    print("Program stopped.")