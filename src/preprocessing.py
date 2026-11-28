import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_dataset(data_dir):

    csv_files = sorted([
        file for file in os.listdir(data_dir)
        if file.endswith(".csv")
    ])

    if not csv_files:
        raise FileNotFoundError("No CSV files found in data/raw")

    print("Number of CSV Files:", len(csv_files))

    df = pd.concat(
        [
            pd.read_csv(
                os.path.join(data_dir, file),
                low_memory=False,
                encoding_errors="replace"
            )
            for file in csv_files
        ],
        ignore_index=True
    )

    print("Dataset Shape:", df.shape)

    return df


def clean_dataset(df):

    df.columns = df.columns.str.strip()

    df = df.drop(
        columns=["Fwd Header Length.1"],
        errors="ignore"
    )

    df["Label"] = df["Label"].astype(str).str.strip()

    df = df.drop_duplicates().reset_index(drop=True)

    df = df.replace([np.inf, -np.inf], np.nan)

    df = df.dropna(
        subset=["Flow Bytes/s", "Flow Packets/s"]
    ).reset_index(drop=True)

    feature_cols = [
        col for col in df.columns
        if col != "Label"
    ]

    df[feature_cols] = df[feature_cols].apply(
        pd.to_numeric,
        errors="coerce"
    )

    non_negative_cols = [
        col for col in feature_cols
        if col not in [
            "Init_Win_bytes_forward",
            "Init_Win_bytes_backward"
        ]
    ]

    df[non_negative_cols] = df[non_negative_cols].mask(
        df[non_negative_cols] < 0
    )

    df["Target"] = (
        df["Label"] != "BENIGN"
    ).astype(np.int64)

    return df


def prepare_data(df):

    original_labels = df["Label"].copy()

    X = df.drop(
        columns=["Label", "Target"]
    )

    y = df["Target"]

    X = X.astype(np.float32)

    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test, labels_train, labels_test = train_test_split(
        X,
        y,
        original_labels,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    train_median = X_train.median()

    X_train = X_train.fillna(train_median)
    X_test = X_test.fillna(train_median)

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.15,
        random_state=42,
        stratify=y_train
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train.to_numpy(),
        "y_val": y_val.to_numpy(),
        "y_test": y_test.to_numpy(),
        "labels_test": labels_test.to_numpy(),
        "scaler": scaler,
        "train_median": train_median,
        "feature_names": feature_names
    }


def preprocess_data(data_dir):

    df = load_dataset(data_dir)

    df = clean_dataset(df)

    data = prepare_data(df)

    del df

    return data