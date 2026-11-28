
import json
from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src.models.classifier import create_resnet18
from src.utils.data_loaders import create_data_loaders
from src.utils.training_utils import get_device


def evaluate_model(dataset_name):

    device = get_device()

    print(f"\n========== {dataset_name.upper()} TEST EVALUATION ==========")

    manifest_override = (
        "outputs/splits/colon_split_grouped.csv"
        if dataset_name == "colon"
        else None
    )

    loaders = create_data_loaders(
        dataset_name,
        manifest_override=manifest_override
    )

    test_loader = loaders["test"]

    model = create_resnet18(
        num_classes=2,
        pretrained=False
    ).to(device)

    checkpoint_name = (
        "best_model_grouped.pth"
        if dataset_name == "colon"
        else "best_model.pth"
    )

    checkpoint_path = (
        Path("models") / dataset_name / checkpoint_name
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    all_predictions = []
    all_labels = []

    print("\nEvaluating test images...")

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device, non_blocking=True)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.tolist()
            )

    class_names = (
        ["benign", "adenocarcinoma"]
        if dataset_name == "colon"
        else ["normal", "polyp"]
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions
    )

    report = classification_report(
        all_labels,
        all_predictions,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    print("\n========== TEST RESULTS ==========")

    print(f"Test Accuracy: {accuracy:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(
        classification_report(
            all_labels,
            all_predictions,
            target_names=class_names,
            zero_division=0
        )
    )

    results = {
        "dataset": dataset_name,
        "test_accuracy": accuracy,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report
    }

    results_filename = (
        "colon_grouped_test_results.json"
        if dataset_name == "colon"
        else f"{dataset_name}_test_results.json"
    )

    output_path = (
        Path("outputs") / "reports" / results_filename
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nResults saved to:", output_path)


if __name__ == "__main__":

    evaluate_model("colon")
