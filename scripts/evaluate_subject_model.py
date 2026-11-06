import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# Load the new model and held-out subject 09 data
model = load_model("gesture_model_subject_test.keras")

X_test = np.load("data/X_subject_test.npy")
y_test = np.load("data/y_subject_test.npy")
classes = np.load("data/subject_test_classes.npy", allow_pickle=True)

print("Loaded test images:", X_test.shape)

# Predict the gesture for each test image
predictions = model.predict(X_test, batch_size=32, verbose=1)
y_pred = np.argmax(predictions, axis=1)

# Create confusion matrix
cm = tf.math.confusion_matrix(
    y_test,
    y_pred,
    num_classes=len(classes)
).numpy()

print("\nCONFUSION MATRIX")
print("Rows = Actual gesture | Columns = Predicted gesture\n")

print("       ", end="")
for i in range(len(classes)):
    print(f"{i:4}", end="")
print()

for i, row in enumerate(cm):
    print(f"{i:2} {classes[i][:10]:10}", end="")
    for value in row:
        print(f"{value:4}", end="")
    print()

# Calculate accuracy for each gesture
print("\nPER-GESTURE ACCURACY")

for i, class_name in enumerate(classes):
    total = np.sum(cm[i])
    correct = cm[i][i]
    accuracy = (correct / total) * 100 if total > 0 else 0
    print(f"{class_name}: {accuracy:.2f}% ({correct}/{total})")