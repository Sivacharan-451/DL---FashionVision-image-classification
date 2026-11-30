
import tensorflow as tf


def create_model():
    model = tf.keras.Sequential([
        # Input image: 28 x 28 pixels
        tf.keras.layers.Input(shape=(28, 28)),

        # Convert 2D image into 1D vector
        tf.keras.layers.Flatten(),

        # Hidden layer 1
        tf.keras.layers.Dense(128, activation="relu"),

        # Hidden layer 2
        tf.keras.layers.Dense(64, activation="relu"),

        # Output layer: 10 fashion categories
        tf.keras.layers.Dense(10, activation="softmax")
    ])

    # Configure the model for training
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
