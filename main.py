import os
import joblib

from src.preprocessing import preprocess_data
from src.train import train_model
from src.evaluate import evaluate_model


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(
    BASE_DIR,
    "data",
    "raw"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "results"
)


def main():

    print("=" * 50)
    print("NETWORK INTRUSION DETECTION")
    print("=" * 50)

    print("\nStep 1: Data Preprocessing")

    data = preprocess_data(DATA_DIR)

    print("\nStep 2: Model Training")

    model, device = train_model(
        data,
        MODEL_DIR
    )

    print("\nStep 3: Model Evaluation")

    results = evaluate_model(
        model,
        data,
        device,
        RESULTS_DIR
    )

    artifacts = {
        "scaler": data["scaler"],
        "train_median": data["train_median"],
        "feature_names": data["feature_names"],
        "threshold": 0.7
    }

    joblib.dump(
        artifacts,
        os.path.join(
            MODEL_DIR,
            "preprocessing_artifacts.joblib"
        )
    )

    print("\nPreprocessing Artifacts Saved!")

    print("\nProject Completed Successfully!")

    print("\nFinal Results:")
    print(results)


if __name__ == "__main__":
    main()