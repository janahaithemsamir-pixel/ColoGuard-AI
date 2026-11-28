
import json
import sys
from pathlib import Path

import torch

from src.models.classifier import create_resnet18
from src.models.trainer import train_model
from src.utils.data_loaders import create_data_loaders
from src.utils.training_config import (
    EPOCHS,
    LEARNING_RATE,
    EARLY_STOPPING_PATIENCE,
    RANDOM_SEED
)
from src.utils.training_utils import (
    set_seed,
    get_device,
    calculate_class_weights
)


def main():

    if len(sys.argv) != 2:
        raise ValueError(
            "Choose a model: colon or endoscopy"
        )

    dataset_name = sys.argv[1].lower()

    if dataset_name not in ("colon", "endoscopy"):
        raise ValueError(
            "Invalid model. Choose colon or endoscopy."
        )

    set_seed(RANDOM_SEED)

    device = get_device()

    print(f"\n========== {dataset_name.upper()} TRAINING ==========")

    manifest_override = (
        "outputs/splits/colon_split_grouped.csv"
        if dataset_name == "colon"
        else None
    )

    loaders = create_data_loaders(
        dataset_name,
        manifest_override=manifest_override
    )

    train_dataset = loaders["train"].dataset

    class_weights = calculate_class_weights(
        train_dataset
    ).to(device)

    print("Class weights:", class_weights.tolist())

    print("\nLoading pretrained ResNet18...")

    model = create_resnet18(
        num_classes=2,
        pretrained=True
    ).to(device)

    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.Adam(
        model.fc.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    checkpoint_name = (
        "best_model_grouped.pth"
        if dataset_name == "colon"
        else "best_model.pth"
    )

    checkpoint_path = (
        Path("models") / dataset_name / checkpoint_name
    )

    print("\nStarting full training...")

    model, history = train_model(
        model=model,
        loaders=loaders,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=EPOCHS,
        patience=EARLY_STOPPING_PATIENCE,
        checkpoint_path=checkpoint_path
    )

    history_filename = (
        "colon_grouped_training_history.json"
        if dataset_name == "colon"
        else f"{dataset_name}_training_history.json"
    )

    history_path = (
        Path("outputs") / "reports" / history_filename
    )

    history_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with history_path.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    print("\nTraining history saved:", history_path)
    print("Training completed successfully.")


if __name__ == "__main__":
    main()
