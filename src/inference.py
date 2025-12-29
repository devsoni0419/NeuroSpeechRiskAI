import os
import joblib

from src.audio_processing import preprocess_audio
from src.feature_extraction import extract_features


BASE_DIR = os.path.dirname(os.path.dirname(__file__))

model = joblib.load(os.path.join(BASE_DIR, "models", "risk_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))

def predict_from_audio(audio_path):
    audio, sr = preprocess_audio(audio_path)
    features = extract_features(audio, sr)
    features_scaled = scaler.transform([features])
    risk = model.predict_proba(features_scaled)[0][1]
    return int(risk * 100)

def get_any_wav(folder):
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(".wav"):
                return os.path.join(root, f)
    return None

if __name__ == "__main__":
    test_folder = os.path.join(
        BASE_DIR,
        "data", "audio", "healthy", "HC_AH"
    )

    wav = get_any_wav(test_folder)
    print("Risk score:", predict_from_audio(wav))
