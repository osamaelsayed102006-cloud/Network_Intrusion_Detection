import os
import pandas as pd

from src.predict import load_model, predict
from sklearn.metrics import classification_report, confusion_matrix


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")

FILES = {
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": ["BENIGN", "DDoS"],
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": ["PortScan"],
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": ["Bot"],
    "Tuesday-WorkingHours.pcap_ISCX.csv": ["FTP-Patator", "SSH-Patator"],
    "Wednesday-workingHours.pcap_ISCX.csv": ["DoS Hulk"],
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": ["Infiltration"]
}

SAMPLES_PER_CLASS = 5


def collect_samples():

    collected = {}

    for file_name, labels in FILES.items():

        file_path = os.path.join(DATA_DIR, file_name)

        for label in labels:
            collected[label] = []

        for chunk in pd.read_csv(
            file_path,
            chunksize=100000,
            low_memory=False,
            encoding_errors="replace"
        ):

            chunk.columns = chunk.columns.str.strip()
            chunk["Label"] = chunk["Label"].astype(str).str.strip()

            for label in labels:

                remaining = SAMPLES_PER_CLASS - sum(
                    len(part) for part in collected[label]
                )

                if remaining > 0:

                    selected = chunk[
                        chunk["Label"] == label
                    ].head(remaining)

                    if not selected.empty:
                        collected[label].append(selected)

            if all(
                sum(len(part) for part in collected[label]) >= SAMPLES_PER_CLASS
                for label in labels
            ):
                break

    samples = []

    for label, parts in collected.items():

        if not parts:
            print(f"Warning: No samples found for {label}")
            continue

        samples.append(pd.concat(parts, ignore_index=True))

    return pd.concat(samples, ignore_index=True)


model, artifacts, device = load_model(MODEL_DIR)

print("Device:", device)
print("Model Loaded Successfully!")

test_data = collect_samples()

actual_labels = test_data["Label"].reset_index(drop=True)

predictions = predict(
    model,
    artifacts,
    test_data,
    device
)

results = pd.concat(
    [
        actual_labels.rename("Actual Label"),
        predictions
    ],
    axis=1
)

results["Actual Class"] = results["Actual Label"].apply(
    lambda label: "BENIGN" if label == "BENIGN" else "ATTACK"
)

print("\nPrediction Results:")
print(results.to_string(index=False))

print("\nClassification Report:")
print(
    classification_report(
        results["Actual Class"],
        results["Class"],
        labels=["BENIGN", "ATTACK"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        results["Actual Class"],
        results["Class"],
        labels=["BENIGN", "ATTACK"]
    )
)

print("\nAccuracy by Attack Type:")
results["Correct"] = (
    results["Actual Class"] == results["Class"]
)

print(
    results.groupby("Actual Label")["Correct"]
    .agg(["sum", "count", "mean"])
)