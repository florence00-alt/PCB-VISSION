import tensorflow as tf
import os

# Check model directory
model_dir = "pcb_cnn_best.keras"

print("Model directory exists:", os.path.isdir(model_dir))
print("Files:", os.listdir(model_dir))

# Rebuild the model architecture
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(224, 224, 3)),
    tf.keras.layers.Rescaling(1./255),

    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

# Load the saved weights
model.load_weights("pcb_cnn_best.keras/model.weights.h5")

# Compile the model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Save the restored model
model.save("pcb_cnn_restored.keras")

print("Model restored successfully!")
model.summary()
