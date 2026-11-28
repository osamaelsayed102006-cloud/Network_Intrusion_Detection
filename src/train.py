import os
import torch

from torch import nn
from torch.utils.data import TensorDataset, DataLoader

from src.model import create_model


def train_model(data, model_dir):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    X_train = torch.tensor(
        data["X_train"],
        dtype=torch.float32
    )

    y_train = torch.tensor(
        data["y_train"],
        dtype=torch.float32
    ).view(-1, 1)

    train_dataset = TensorDataset(
        X_train,
        y_train
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=2048,
        shuffle=True
    )

    num_negative = (y_train == 0).sum()
    num_positive = (y_train == 1).sum()

    pos_weight = (
        num_negative / num_positive
    ).to(device)

    print("Positive Weight:", pos_weight.item())

    model = create_model(
        input_features=X_train.shape[1],
        device=device
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    epochs = 5

    for epoch in range(epochs):

        model.train()

        total_loss = 0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            outputs = model(X_batch)

            loss = criterion(
                outputs,
                y_batch
            )

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)

        print(
            f"Epoch {epoch + 1}/{epochs}, Loss: {average_loss:.4f}"
        )

    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(
        model_dir,
        "intrusion_detection_model.pth"
    )

    torch.save(
        model.state_dict(),
        model_path
    )

    print("\nModel Saved Successfully!")

    return model, device