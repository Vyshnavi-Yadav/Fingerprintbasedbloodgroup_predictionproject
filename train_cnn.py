import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import tensorflow as tf

# Define dataset path
dataset_path = "dataset_blood_group"
model_save_path = "model/blood_group_model.h5"

# Image settings
image_size = (128, 128)
num_classes = 8  # Number of blood group classes

# Blood group mapping
blood_group_mapping = {
    0: "A-", 1: "A+", 2: "AB-", 3: "AB+",
    4: "B-", 5: "B+", 6: "O-", 7: "O+"
}

# Function to load dataset
def load_dataset(dataset_path):
    X, y = [], []
    for label, blood_group in blood_group_mapping.items():
        group_folder = os.path.join(dataset_path, blood_group)
        if not os.path.exists(group_folder):
            print(f"Warning: Folder for {blood_group} does not exist!")
            continue
        for file_name in os.listdir(group_folder):
            file_path = os.path.join(group_folder, file_name)
            image = cv2.imread(file_path, cv2.IMREAD_COLOR)  # Read as color image
            if image is not None:
                image = cv2.resize(image, image_size)  # Resize to (128,128)
                image = image / 255.0  # Normalize pixel values
                X.append(image)
                y.append(label)
    
    return np.array(X), np.array(y)

# Load dataset
print("Loading dataset...")
X, y = load_dataset(dataset_path)

# One-hot encode labels
y_encoded = to_categorical(y, num_classes=num_classes)

# Split into training & testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Data augmentation
datagen = ImageDataGenerator(rotation_range=10, zoom_range=0.1, horizontal_flip=True)
datagen.fit(X_train)

# Define CNN Model
def create_cnn_model():
    model = Sequential([
        Conv2D(32, (3, 3), activation="relu", input_shape=(128, 128, 3)),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(num_classes, activation="softmax")
    ])
    
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model

# Train the CNN Model
print("Training model...")
cnn_model = create_cnn_model()
cnn_model.fit(datagen.flow(X_train, y_train, batch_size=32), validation_data=(X_test, y_test), epochs=15)

# Evaluate Model
train_acc = cnn_model.evaluate(X_train, y_train)[1]
test_acc = cnn_model.evaluate(X_test, y_test)[1]
print(f"Training Accuracy: {train_acc * 100:.2f}%")
print(f"Testing Accuracy: {test_acc * 100:.2f}%")

# Save the trained model
print(f"Saving model to {model_save_path}...")
cnn_model.save(model_save_path)
print("Model saved successfully!")
