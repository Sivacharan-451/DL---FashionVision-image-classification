
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from model import create_model

# Fashion-MNIST class names
class_names = [
    "T-shirt/Top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

# Load dataset
(x_train, y_train), (x_test, y_test) = (
    tf.keras.datasets.fashion_mnist.load_data()
)

# Normalize images
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Create model
model = create_model()

# Train model
print("Training model...")

model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.1
)

print("\nTraining completed!")

# Evaluate model using test dataset
print("\nEvaluating model...")

test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=1
)

print("\nTest Results")
print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")

# Make predictions for test images
predictions = model.predict(x_test)

# Display predictions for 10 images
plt.figure(figsize=(12, 6))

for i in range(10):
    predicted_label = np.argmax(predictions[i])
    actual_label = y_test[i]

    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i], cmap="gray")

    color = "green" if predicted_label == actual_label else "red"

    plt.title(
        f"Predicted: {class_names[predicted_label]}\n"
        f"Actual: {class_names[actual_label]}",
        color=color,
        fontsize=9
    )

    plt.axis("off")

plt.tight_layout()
plt.show()

print("\nModel evaluation completed!")


# Save the trained model
model.save("fashion_model.keras")

print("\nModel saved successfully!")
print("Saved file: fashion_model.keras")

