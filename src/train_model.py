import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from src.dataset_loader import load_training_data


os.makedirs("models", exist_ok=True)

def train():
    X, y = load_training_data()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )

    model.fit(X_scaled, y)

    joblib.dump(model, "models/risk_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")

    print("Model trained successfully")

if __name__ == "__main__":
    train()
