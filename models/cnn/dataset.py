from pathlib import Path

import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data/splits/forecast_windows"

BATCH_SIZE = 64


def load_windows(split):

    file_path = DATA_DIR / f"{split}_windows.npz"

    with np.load(file_path) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.float32)

    return X, y


def calculate_normalisation():

    X_train, _ = load_windows("train")

    mean = float(X_train.mean())
    std = float(X_train.std())

    if std <= 0:
        raise ValueError("Invalid standard deviation.")

    return mean, std


class EnergyDataset(Dataset):

    def __init__(self, split, mean, std):

        X, y = load_windows(split)

        X = (X - mean) / std
        y = (y - mean) / std

        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()

        self.X = self.X.unsqueeze(1)

    def __len__(self):

        return len(self.X)

    def __getitem__(self, index):

        return self.X[index], self.y[index]


def create_dataloaders(batch_size=BATCH_SIZE):

    mean, std = calculate_normalisation()

    train_dataset = EnergyDataset(
        "train", mean, std
    )

    validation_dataset = EnergyDataset(
        "validation", mean, std
    )

    generator = torch.Generator().manual_seed(42)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, validation_loader, mean, std


if __name__ == "__main__":

    train_loader, val_loader, mean, std = (
        create_dataloaders()
    )

    X_batch, y_batch = next(iter(train_loader))

    print("CNN DATASET VERIFICATION")
    print("=" * 60)

    print("Training mean:", mean)
    print("Training std:", std)

    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))

    print("Input shape:", X_batch.shape)
    print("Target shape:", y_batch.shape)

    print("\nDataset preparation successful.")