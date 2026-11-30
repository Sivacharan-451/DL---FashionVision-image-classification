
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Fashion-MNIST class names
class_names = [
    "T-shirt / Top",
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

# Streamlit page configuration
st.set_page_config(
    page_title="Fashion Item Classification",
    page_icon="👕",
    layout="centered"
)

# Application title
st.title("Fashion Item Classification")
st.write(
    "Upload a clothing image and let the deep learning "
    "model predict its category."
)

# Load the trained model only once
@st.cache_resource
def load_fashion_model():
    return tf.keras.models.load_model("fashion_model.keras")


model = load_fashion_model()

# Upload image
uploaded_file = st.file_uploader(
    "Upload a clothing image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Read uploaded image
    image = Image.open(uploaded_file)

    # Display original image
    st.subheader("Uploaded Image")
    st.image(image, caption="Your uploaded clothing image")

    # Preprocess image
    image = image.convert("L")
    image = image.resize((28, 28))

    image_array = np.array(image)
    image_array = image_array.astype("float32") / 255.0

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Make prediction
    predictions = model.predict(image_array, verbose=0)

    predicted_index = np.argmax(predictions[0])
    predicted_class = class_names[predicted_index]

    confidence = predictions[0][predicted_index] * 100

    # Display prediction
    st.subheader("Prediction Result")

    st.success(f"Predicted Fashion Item: {predicted_class}")

    st.metric(
        label="Prediction Confidence",
        value=f"{confidence:.2f}%"
    )

    # Display probabilities for all classes
    st.subheader("Class Probabilities")

    for i, class_name in enumerate(class_names):
        probability = float(predictions[0][i])

        st.write(f"{class_name}: {probability * 100:.2f}%")
        st.progress(probability)
