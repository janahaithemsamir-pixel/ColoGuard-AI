
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from torch.utils.data import Dataset, DataLoader

from src.models.classifier import create_resnet18
from src.utils.training_config import (
    BATCH_SIZE,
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
from src.utils.transforms import get_transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_CONFIG = {
    "colon": {
        "manifest": "outputs/splits/colon_split_grouped.csv",
        "group_column": "original_tile_group_id",
        "class_mapping": {
            "benign": 0,
            "adenocarcinoma": 1
        }
    },
    "endoscopy": {
        "manifest": "outputs/splits/endoscopy_split.csv",
        "group_column": "group_id",
        "class_mapping": {
            "normal": 0,
            "polyp": 1
        }
    }
}


class CrossValidationDataset(Dataset):

    def __init__(self, records, class_mapping, transform=None):

        self.transform = transform
        self.samples = []

        for _, row in records.iterrows():

            label_name = row["class_label"]

            if label_name not in class_mapping:
                raise ValueError(
                    f"Unknown class label: {label_name}"
                )

            image_path = Path(row["image_path"])

            if not image_path.is_absolute():
                image_path = PROJECT_ROOT / image_path

            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image not found: {image_path}"
                )

            label = class_mapping[label_name]

            self.samples.append((image_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def load_cv_records(dataset_name):

    config = DATASET_CONFIG[dataset_name]

    manifest_path = PROJECT_ROOT / config["manifest"]

    records = pd.read_csv(manifest_path)

    required_columns = {
        "image_path",
        "class_label",
        "split",
        config["group_column"]
    }

    if not required_columns.issubset(records.columns):
        raise ValueError(
            "Manifest is missing required columns."
        )

    # Never include the independent test set in CV.
    records = records[
        records["split"].isin(["train", "validation"])
    ].copy()

    if records.empty:
        raise ValueError("No training/validation records found.")

    group_column = config["group_column"]

    if records[group_column].isna().any():
        raise ValueError("Missing group IDs detected.")

    # A group may contain multiple labels.
    # This is allowed: all its images remain in one fold.
    print("\nDataset:", dataset_name)
    print("Images:", len(records))
    print("Unique groups:", records[group_column].nunique())
    print("\nClass distribution:")
    print(records["class_label"].value_counts())

    return records.reset_index(drop=True)


def run_training_epoch(model, loader, criterion, optimizer, device):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        correct += (
            outputs.argmax(dim=1) == labels
        ).sum().item()

        total += batch_size

    return total_loss / total, correct / total


def evaluate_model(model, loader, criterion, device):

    model.eval()

    total_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    average_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    return (
        average_loss,
        accuracy,
        np.array(all_labels),
        np.array(all_predictions)
    )


def train_one_fold(
    dataset_name,
    fold_number,
    train_records,
    validation_records,
    class_mapping,
    device
):

    print("\n" + "=" * 60)
    print(f"{dataset_name.upper()} - FOLD {fold_number}")
    print("=" * 60)

    set_seed(RANDOM_SEED + fold_number)

    train_dataset = CrossValidationDataset(
        train_records,
        class_mapping,
        transform=get_transforms(dataset_name, "train")
    )

    validation_dataset = CrossValidationDataset(
        validation_records,
        class_mapping,
        transform=get_transforms(dataset_name, "validation")
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    class_weights = calculate_class_weights(
        train_dataset
    ).to(device)

    print("Class weights:", class_weights.tolist())
    print("Training images:", len(train_dataset))
    print("Validation images:", len(validation_dataset))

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

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "validation_loss": [],
        "validation_accuracy": []
    }

    best_validation_loss = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(EPOCHS):

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_loss, train_accuracy = run_training_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        validation_loss, validation_accuracy, _, _ = evaluate_model(
            model,
            validation_loader,
            criterion,
            device
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)

        history["validation_loss"].append(validation_loss)
        history["validation_accuracy"].append(validation_accuracy)

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.4f}"
        )

        print(
            f"Validation Loss: {validation_loss:.4f} | "
            f"Validation Accuracy: {validation_accuracy:.4f}"
        )

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1

            epochs_without_improvement = 0

            print("Best fold model updated.")

        else:

            epochs_without_improvement += 1

            print(
                "No improvement:",
                epochs_without_improvement,
                "/",
                EARLY_STOPPING_PATIENCE
            )

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

            print("Early stopping triggered.")
            break

    if best_state is None:
        raise RuntimeError("No valid model produced for this fold.")

    # Evaluate using the best validation-loss checkpoint.
    model.load_state_dict(best_state)

    validation_loss, validation_accuracy, y_true, y_pred = evaluate_model(
        model,
        validation_loader,
        criterion,
        device
    )

    fold_result = {
        "fold": fold_number,
        "best_epoch": best_epoch,
        "validation_loss": float(validation_loss),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        ).tolist(),
        "history": history
    }

    print("\nFold results:")
    print("Accuracy:", round(fold_result["accuracy"] * 100, 2), "%")
    print("Macro F1:", round(fold_result["f1_macro"] * 100, 2), "%")
    print("Best epoch:", best_epoch)

    del model
    del optimizer
    del train_loader
    del validation_loader

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return fold_result


def calculate_summary(fold_results):

    metric_names = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro"
    ]

    summary = {}

    for metric in metric_names:

        values = [
            result[metric]
            for result in fold_results
        ]

        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1))
        }

    return summary


def run_cross_validation(dataset_name, folds=5):

    if dataset_name not in DATASET_CONFIG:
        raise ValueError(
            "Choose colon or endoscopy."
        )

    set_seed(RANDOM_SEED)

    device = get_device()

    config = DATASET_CONFIG[dataset_name]

    records = load_cv_records(dataset_name)

    labels = records["class_label"].map(
        config["class_mapping"]
    ).to_numpy()

    groups = records[config["group_column"]].to_numpy()

    splitter = StratifiedGroupKFold(
        n_splits=folds,
        shuffle=True,
        random_state=RANDOM_SEED
    )

    fold_results = []

    for fold_number, (train_indices, validation_indices) in enumerate(
        splitter.split(records, labels, groups),
        start=1
    ):

        train_records = records.iloc[train_indices].reset_index(drop=True)

        validation_records = records.iloc[
            validation_indices
        ].reset_index(drop=True)

        # Confirm no group is shared between fold partitions.
        train_groups = set(
            train_records[config["group_column"]]
        )

        validation_groups = set(
            validation_records[config["group_column"]]
        )

        if train_groups.intersection(validation_groups):
            raise RuntimeError(
                "Group leakage detected between fold partitions."
            )

        # Both classes must be represented in each partition.
        if train_records["class_label"].nunique() != 2:
            raise RuntimeError(
                f"Fold {fold_number} training data is missing a class."
            )

        if validation_records["class_label"].nunique() != 2:
            raise RuntimeError(
                f"Fold {fold_number} validation data is missing a class."
            )

        result = train_one_fold(
            dataset_name,
            fold_number,
            train_records,
            validation_records,
            config["class_mapping"],
            device
        )

        fold_results.append(result)

    summary = calculate_summary(fold_results)

    output_dir = (
        PROJECT_ROOT / "outputs" / "cross_validation"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output = {
        "dataset": dataset_name,
        "folds": folds,
        "group_column": config["group_column"],
        "images_used": len(records),
        "test_set_used": False,
        "fold_results": fold_results,
        "summary": summary
    }

    output_path = output_dir / f"{dataset_name}_5fold_results.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    summary_rows = []

    for result in fold_results:

        summary_rows.append({
            "fold": result["fold"],
            "best_epoch": result["best_epoch"],
            "accuracy": result["accuracy"],
            "precision_macro": result["precision_macro"],
            "recall_macro": result["recall_macro"],
            "f1_macro": result["f1_macro"]
        })

    csv_path = output_dir / f"{dataset_name}_5fold_results.csv"

    pd.DataFrame(summary_rows).to_csv(
        csv_path,
        index=False
    )

    print("\n" + "=" * 60)
    print(f"{dataset_name.upper()} CROSS-VALIDATION SUMMARY")
    print("=" * 60)

    for metric, values in summary.items():

        print(
            f"{metric}: "
            f"{values['mean'] * 100:.2f}% "
            f"+/- {values['std'] * 100:.2f}%"
        )

    print("\nJSON saved:", output_path)
    print("CSV saved:", csv_path)


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "dataset",
        choices=["colon", "endoscopy"]
    )

    parser.add_argument(
        "--folds",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if args.folds < 2:
        parser.error("--folds must be at least 2.")

    run_cross_validation(
        args.dataset,
        folds=args.folds
    )
