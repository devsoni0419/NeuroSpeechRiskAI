import os
import joblib
import shap
import matplotlib.pyplot as plt
import numpy as np

from src.audio_processing import preprocess_audio
from src.feature_extraction import extract_features


BASE_DIR = os.path.dirname(os.path.dirname(__file__))

model = joblib.load(os.path.join(BASE_DIR, "models", "risk_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))

FEATURE_NAMES = [f"MFCC_{i+1}" for i in range(13)]

def explain_audio(audio_path):
    audio, sr = preprocess_audio(audio_path)
    features = extract_features(audio, sr)
    features_scaled = scaler.transform([features])

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(features_scaled)

    # ✅ Handle both SHAP output formats safely
    if isinstance(shap_values, list):
        shap_vals = shap_values[1]
    else:
        shap_vals = shap_values

    shap.summary_plot(
        shap_vals,
        features_scaled,
        feature_names=FEATURE_NAMES,
        plot_type="bar",
        show=True
    )

if __name__ == "__main__":
    test_folder = os.path.join(
        BASE_DIR,
        "data", "audio", "healthy", "HC_AH"
    )

    wav_file = None
    for root, _, files in os.walk(test_folder):
        for f in files:
            if f.lower().endswith(".wav"):
                wav_file = os.path.join(root, f)
                break
        if wav_file:
            break

    if wav_file is None:
        raise FileNotFoundError("No WAV file found for explainability")

    print("Explaining prediction for:", wav_file)
    explain_audio(wav_file)
