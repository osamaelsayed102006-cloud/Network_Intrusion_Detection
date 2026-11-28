import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


def get_probabilities(model, X, y, device):

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y,
        dtype=torch.float32
    )

    dataset = TensorDataset(
        X_tensor,
        y_tensor
    )

    loader = DataLoader(
        dataset,
        batch_size=2048,
        shuffle=False
    )

    probabilities = []
    targets = []

    model.eval()

    with torch.inference_mode():

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(device)

            outputs = model(X_batch)

            batch_probabilities = torch.sigmoid(outputs)

            probabilities.extend(
                batch_probabilities.cpu().numpy().flatten()
            )

            targets.extend(
                y_batch.numpy().flatten()
            )

    return np.array(probabilities), np.array(targets)


def evaluate_model(model, data, device, results_dir):

    os.makedirs(results_dir, exist_ok=True)

    val_probabilities, val_targets = get_probabilities(
        model,
        data["X_val"],
        data["y_val"],
        device
    )

    print("\nValidation Threshold Analysis")

    for threshold in np.arange(0.1, 1.0, 0.1):

        predictions = (
            val_probabilities >= threshold
        ).astype(int)

        accuracy = accuracy_score(
            val_targets,
            predictions
        )

        precision = precision_score(
            val_targets,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            val_targets,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            val_targets,
            predictions,
            zero_division=0
        )

        print(f"\nThreshold: {threshold:.1f}")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")

    threshold = 0.7

    test_probabilities, test_targets = get_probabilities(
        model,
        data["X_test"],
        data["y_test"],
        device
    )

    test_predictions = (
        test_probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        test_targets,
        test_predictions
    )

    precision = precision_score(
        test_targets,
        test_predictions,
        zero_division=0
    )

    recall = recall_score(
        test_targets,
        test_predictions,
        zero_division=0
    )

    f1 = f1_score(
        test_targets,
        test_predictions,
        zero_division=0
    )

    cm = confusion_matrix(
        test_targets,
        test_predictions
    )

    print("\nFinal Test Results")

    print("Threshold:", threshold)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["BENIGN", "ATTACK"]
    )

    disp.plot(values_format="d")

    plt.title("Confusion Matrix - Threshold 0.7")
    plt.tight_layout()

    plt.savefig(
        os.path.join(results_dir, "confusion_matrix.png")
    )

    plt.close()

    error_df = pd.DataFrame({
        "Actual": test_targets.astype(int),
        "Predicted": test_predictions,
        "Probability": test_probabilities,
        "Original_Label": data["labels_test"]
    })

    false_negatives = error_df[
        (error_df["Actual"] == 1) &
        (error_df["Predicted"] == 0)
    ]

    false_positives = error_df[
        (error_df["Actual"] == 0) &
        (error_df["Predicted"] == 1)
    ]

    print("\nFalse Negatives:", len(false_negatives))
    print("False Positives:", len(false_positives))

    print("\nMissed Attacks:")
    print(false_negatives["Original_Label"].value_counts())

    print("\nBenign Classified as Attacks:")
    print(false_positives["Original_Label"].value_counts())

    false_negatives.to_csv(
        os.path.join(results_dir, "false_negatives.csv"),
        index=False
    )

    false_positives.to_csv(
        os.path.join(results_dir, "false_positives.csv"),
        index=False
    )

    results = {
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "False Negatives": len(false_negatives),
        "False Positives": len(false_positives)
    }

    pd.DataFrame([results]).to_csv(
        os.path.join(results_dir, "evaluation_results.csv"),
        index=False
    )

    return results