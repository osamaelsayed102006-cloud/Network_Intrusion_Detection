import joblib
import numpy as np
import pandas as pd
import torch

from src.model import create_model


def load_model(model_dir):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model_path = f"{model_dir}/intrusion_detection_model.pth"

    artifacts_path = f"{model_dir}/preprocessing_artifacts.joblib"

    artifacts = joblib.load(artifacts_path)

    model = create_model(
        input_features=len(artifacts["feature_names"]),
        device=device
    )

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device
        )
    )

    model.eval()

    return model, artifacts, device


def predict(model, artifacts, data, device):

    df = data.copy()

    df.columns = df.columns.str.strip()

    df = df.drop(
        columns=["Fwd Header Length.1", "Label", "Target"],
        errors="ignore"
    )

    feature_names = artifacts["feature_names"]

    df = df.reindex(
        columns=feature_names
    )

    df = df.apply(
        pd.to_numeric,
        errors="coerce"
    )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    non_negative_cols = [
        col for col in feature_names
        if col not in [
            "Init_Win_bytes_forward",
            "Init_Win_bytes_backward"
        ]
    ]

    df[non_negative_cols] = df[non_negative_cols].mask(
        df[non_negative_cols] < 0
    )

    df = df.fillna(
        artifacts["train_median"]
    )

    X = artifacts["scaler"].transform(df)

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    ).to(device)

    model.eval()

    with torch.inference_mode():

        outputs = model(X_tensor)

        probabilities = torch.sigmoid(outputs)

        probabilities = probabilities.cpu().numpy().flatten()

    threshold = artifacts["threshold"]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    results = pd.DataFrame({
        "Probability": probabilities,
        "Prediction": predictions,
        "Class": np.where(
            predictions == 1,
            "ATTACK",
            "BENIGN"
        )
    })

    return results