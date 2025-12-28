import tensorflow as tf
from tensorflow.keras import layers, models # type: ignore
import numpy as np
import os

def train_and_save_model():
    print("Loading MNIST dataset...")
    # 1. Load Data
    mnist = tf.keras.datasets.mnist
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # 2. Preprocess Data
    # Normalize pixel values to be between 0 and 1
    x_train, x_test = x_train / 255.0, x_test / 255.0

    # Reshape to include channel dimension (28, 28, 1) needed for CNN
    x_train = x_train.reshape((x_train.shape[0], 28, 28, 1))
    x_test = x_test.reshape((x_test.shape[0], 28, 28, 1))

    print("Building model...")
    # 3. Build Convolutional Neural Network (CNN)
    model = models.Sequential([
        # First Convolutional Layer
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        
        # Second Convolutional Layer
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Flatten and Dense Layers
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2), # Prevents overfitting
        layers.Dense(10, activation='softmax') # Output layer (digits 0-9)
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    # 4. Train Model
    print("Training model (this may take a minute)...")
    model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))

    # 5. Save Model
    model_name = 'digit_recog_model.keras'
    model.save(model_name)
    print(f"Success! Model saved as '{model_name}'")

if __name__ == "__main__":
    train_and_save_model()