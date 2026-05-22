import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.utils import to_categorical

# Same settings as data collection
ACTIONS = np.array(['hello', 'thanks', 'help'])
NO_SEQUENCES = 30
SEQUENCE_LENGTH = 30
DATA_PATH = os.path.join('lstm_dataset')

def train_model():
    print("Loading sequence data...")
    label_map = {label:num for num, label in enumerate(ACTIONS)}
    sequences, labels = [], []
    
    for action in ACTIONS:
        for sequence in range(NO_SEQUENCES):
            window = []
            for frame_num in range(SEQUENCE_LENGTH):
                res = np.load(os.path.join(DATA_PATH, action, str(sequence), "{}.npy".format(frame_num)))
                window.append(res)
            sequences.append(window)
            labels.append(label_map[action])

    X = np.array(sequences) # Shape: (Total_Videos, 30_Frames, 63_Points)
    y = to_categorical(labels).astype(int)

    print("Building LSTM Model...")
    model = Sequential()
    # LSTM Layers motion samajhne ke liye
    model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 63)))
    model.add(LSTM(128, return_sequences=True, activation='relu'))
    model.add(LSTM(64, return_sequences=False, activation='relu'))
    
    model.add(Dense(64, activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(ACTIONS.shape[0], activation='softmax'))

    model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])
    
    print("Training started...")
    model.fit(X, y, epochs=100, batch_size=8)
    
    os.makedirs('models', exist_ok=True)
    model.save('models/lstm_model.h5')
    print("✅ LSTM Model Saved Successfully!")

if __name__ == "__main__":
    train_model()