import random

import numpy as np
import torch


def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    return device


def calculate_class_weights(dataset, num_classes=2):

    labels = [label for _, label in dataset.samples]

    counts = np.bincount(
        labels,
        minlength=num_classes
    )

    if np.any(counts == 0):
        raise ValueError("A class has no training images.")

    weights = len(labels) / (num_classes * counts)

    return torch.tensor(
        weights,
        dtype=torch.float32
    )
