
import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("gesture_model_gray.keras")
classes = np.load("data/classes.npy")

print("Model input shape:", model.input_shape)
print("Model output shape:", model.output_shape)

print("\nClasses:")
for i, name in enumerate(classes):
    print(i, name)

print("\nModel loaded successfully.")
