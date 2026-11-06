import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# -----------------------------
# 1. Load combined dataset
# -----------------------------
print("Loading combined dataset...")

X = np.load("data/X_combined.npy")
y = np.load("data/y_combined.npy")

print("X shape:", X.shape)
print("y shape:", y.shape)

# -----------------------------
# 2. Build CNN model
# -----------------------------
print("\nBuilding CNN model...")

model = models.Sequential([
    layers.Input(shape=(64, 64, 1)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),

    layers.Dense(10, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# 3. Train CNN
# -----------------------------
print("\nStarting training...")

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

history = model.fit(
    X,
    y,
    epochs=15,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],
    shuffle=True
)

# -----------------------------
# 4. Save new model
# -----------------------------
model.save("gesture_model_webcam.keras")

print("\nTraining completed!")
print("New model saved as gesture_model_webcam.keras")