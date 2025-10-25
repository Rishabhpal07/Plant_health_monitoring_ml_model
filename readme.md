Plant Health Monitoring ML Model

This is a simple machine learning project that trains a K-Nearest Neighbors (KNN) model to classify images of plant leaves from the PlantVillage dataset.

The goal is to identify a plant's disease (e.g., Pepper__bell___Bacterial_spot) or health status (Pepper__bell___healthy) just by looking at a photo of its leaf.

Features

Loads and processes thousands of images from a nested folder structure.

Automatically resizes all images to a uniform (64, 64) size.

Converts images to grayscale and "flattens" them into data arrays.

Trains a scikit-learn KNeighborsClassifier on the image data.

Tests the model's accuracy on a "held-out" test set (20% of the data).

How to Run This Project

Follow these steps to set up and run the model yourself.

1. (Optional) Create a Virtual Environment

It's good practice to keep project libraries separate.

# Create a virtual environment named 'venv'
python3 -m venv venv

# Activate the environment
source venv/bin/activate


2. Install Dependencies

This project requires scikit-learn, numpy, and Pillow (for image processing).

pip3 install scikit-learn numpy Pillow


4. Run the Model

Once your libraries are installed and your data folder is in place, you can run the script:

python3 train.py


Results

The simple KNN model achieved an accuracy of ~41.18% on the test set.

This is a strong starting point! It proves the model is learning patterns, as it performs much better than a random guess. To achieve higher accuracy (e.g., 90%+), a more advanced model like a Convolutional Neural Network (CNN) using TensorFlow or PyTorch would be the next step.