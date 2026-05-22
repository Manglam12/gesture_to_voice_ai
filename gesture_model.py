import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
import pandas as pd
import numpy as np
import os

def build_and_train_model(csv_path='dataset/gesture_data.csv', model_save_path='models/gesture_model.h5'):
    # Note: You must create the dataset first! This code assumes it exists.
    if not os.path.exists(csv_path):
        print(f"Error: Dataset {csv_path} not found. Please create it first.")
        return

    # Load data
    data = pd.read_csv(csv_path)
    X = data.iloc[:, :-1].values # First 63 columns are landmarks
    y = data.iloc[:, -1].values  # Last column is the label

    # Define model architecture (63 inputs -> 128 -> 64 -> N outputs)
    num_classes = len(np.unique(y))
    
    model = Sequential([
        Dense(128, activation='relu', input_shape=(63,)),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    print("Training model...")
    model.fit(X, y, epochs=50, batch_size=32, validation_split=0.2)
    
    # Save the model
    os.makedirs('models', exist_ok=True)
    model.save(model_save_path)
    print(f"Model saved to {model_save_path}")

if __name__ == "__main__":
    build_and_train_model()