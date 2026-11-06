import os
import cv2
import numpy as np

# -----------------------------
# 1. Load original training data
# -----------------------------
print("Loading original training data...")

X_original = np.load("data/X_subject_train.npy")
y_original = np.load("data/y_subject_train.npy")

print("Original images:", len(X_original))

# -----------------------------
# 2. Load webcam images
# -----------------------------
print("\nLoading webcam images...")

webcam_folder = "webcam_dataset"

# Same class order used by the original model
class_names = [
    "01_palm",
    "02_l",
    "03_fist",
    "04_fist_moved",
    "05_thumb",
    "06_index",
    "07_ok",
    "08_palm_moved",
    "09_c",
    "10_down"
]

X_webcam = []
y_webcam = []

for class_index, class_name in enumerate(class_names):

    class_folder = os.path.join(webcam_folder, class_name)

    if not os.path.exists(class_folder):
        print(f"{class_name}: no webcam folder found")
        continue

    image_files = [
        f for f in os.listdir(class_folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    for image_file in image_files:

        image_path = os.path.join(class_folder, image_file)

        # Read image in grayscale
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            continue

        # Resize to the CNN's required input size
        image = cv2.resize(image, (64, 64))

        # Normalize pixel values
        image = image.astype("float32") / 255.0

        # Add channel dimension
        image = np.expand_dims(image, axis=-1)

        X_webcam.append(image)
        y_webcam.append(class_index)

    print(f"{class_name}: {len(image_files)} webcam images")

# Convert lists to NumPy arrays
X_webcam = np.array(X_webcam, dtype="float32")
y_webcam = np.array(y_webcam, dtype="int64")

print("\nTotal webcam images:", len(X_webcam))

# -----------------------------
# 3. Combine original + webcam
# -----------------------------
print("\nCombining datasets...")

X_combined = np.concatenate((X_original, X_webcam), axis=0)
y_combined = np.concatenate((y_original, y_webcam), axis=0)

# Shuffle the combined data
indices = np.random.permutation(len(X_combined))

X_combined = X_combined[indices]
y_combined = y_combined[indices]

# -----------------------------
# 4. Save new combined dataset
# -----------------------------
os.makedirs("data", exist_ok=True)

np.save("data/X_combined.npy", X_combined)
np.save("data/y_combined.npy", y_combined)

print("\nCombined dataset saved successfully!")
print("X shape:", X_combined.shape)
print("y shape:", y_combined.shape)
print("Total images:", len(X_combined))