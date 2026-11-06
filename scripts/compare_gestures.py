import os
import cv2
import matplotlib.pyplot as plt

dataset_path = "leapGestRecog"
subject = "09"

gesture_a = "03_fist"
gesture_b = "04_fist_moved"

folder_a = os.path.join(dataset_path, subject, gesture_a)
folder_b = os.path.join(dataset_path, subject, gesture_b)

images_a = sorted(os.listdir(folder_a))[:5]
images_b = sorted(os.listdir(folder_b))[:5]

plt.figure(figsize=(12, 5))

for i, filename in enumerate(images_a):
    image = cv2.imread(
        os.path.join(folder_a, filename),
        cv2.IMREAD_GRAYSCALE
    )

    plt.subplot(2, 5, i + 1)
    plt.imshow(image, cmap="gray")
    plt.title("03_fist")
    plt.axis("off")

for i, filename in enumerate(images_b):
    image = cv2.imread(
        os.path.join(folder_b, filename),
        cv2.IMREAD_GRAYSCALE
    )

    plt.subplot(2, 5, i + 6)
    plt.imshow(image, cmap="gray")
    plt.title("04_fist_moved")
    plt.axis("off")

plt.tight_layout()
plt.savefig("gesture_comparison.png")
print("Saved as gesture_comparison.png")
plt.show()