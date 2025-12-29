import os
import numpy as np
from audio_processing import preprocess_audio
from feature_extraction import extract_features

def load_class(folder, label):
    X, y = [], []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(".wav"):
                path = os.path.join(root, f)
                audio, sr = preprocess_audio(path)
                features = extract_features(audio, sr)
                X.append(features)
                y.append(label)
    return X, y

def load_training_data():
    healthy_path = "data/audio/healthy/HC_AH"
    parkinson_path = "data/audio/parkinsons/PD_AH"

    X_h, y_h = load_class(healthy_path, 0)
    X_p, y_p = load_class(parkinson_path, 1)

    X = np.array(X_h + X_p)
    y = np.array(y_h + y_p)

    return X, y
