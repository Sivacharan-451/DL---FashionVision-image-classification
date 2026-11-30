
# Fashion Item Classification using Deep Learning

## Project Overview

Fashion Item Classification is a deep learning project that identifies
fashion items from images using a neural network.

The model is trained using the Fashion-MNIST dataset and classifies
images into 10 clothing categories.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Streamlit
- Pillow

## Dataset

Fashion-MNIST contains 70,000 grayscale clothing images.

- 60,000 training images
- 10,000 testing images
- Image size: 28 x 28 pixels
- Number of classes: 10

## Fashion Categories

1. T-shirt / Top
2. Trouser
3. Pullover
4. Dress
5. Coat
6. Sandal
7. Shirt
8. Sneaker
9. Bag
10. Ankle boot

## Project Structure

FashionItemClassification/
- app.py
- model.py
- train.py
- fashion_model.keras
- requirements.txt
- README.md
- .gitignore

## Installation

Install the required libraries:

pip install -r requirements.txt

## Train the Model

Run:

python train.py

The model will be trained and saved as:

fashion_model.keras

## Run the Application

Run the Streamlit application:

streamlit run app.py

Open the local URL displayed in the terminal.

## Features

- Fashion image classification
- Deep learning neural network
- Image upload interface
- Prediction confidence
- Class probability visualization

## Learning Outcomes

- Understanding neural networks
- Dataset loading and preprocessing
- Image normalization
- Model training and evaluation
- Saving and loading trained models
- Building a Streamlit application

## Disclaimer

The model is trained on Fashion-MNIST images.
Predictions on real-world clothing photographs may be inaccurate
because real images differ from the training dataset.
