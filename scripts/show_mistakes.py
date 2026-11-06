import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

model = load_model("gesture_model_subject_test.keras")

X_test = np.load("data/X_subject_test.npy")
y_test = np.load("data/y_subject_test.npy")
classes = np.load("data/subject_test_classes.npy", allow_pickle=True)

predictions = model.predict(X_test, batch_size=32, verbose=1)
y_pred = np.argmax(predictions, axis=1)

wrong_indices = np.where(y_pred != y_test)[0]

print("Total wrong predictions:", len(wrong_indices))

# Display the first 12 mistakes in one figure
count = min(12, len(wrong_indices))
plt.figure(figsize=(12, 10))

for i, index in enumerate(wrong_indices[:count]):
    image = X_test[index].squeeze()
    actual = classes[y_test[index]]
    predicted = classes[y_pred[index]]

    plt.subplot(3, 4, i + 1)
    plt.imshow(image, cmap="gray")
    plt.title(f"Actual: {actual}\nPredicted: {predicted}", fontsize=8)
    plt.axis("off")

plt.tight_layout()
plt.savefig("mistakes_preview.png")
print("Saved image as mistakes_preview.png")
plt.show()