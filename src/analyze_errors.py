import csv
from pathlib import Path

import torch

from src.models.classifier import create_resnet18
from src.utils.data_loaders import create_data_loaders
from src.utils.training_utils import get_device


def analyze_errors(dataset_name):

    device = get_device()

    print(f"\n========== {dataset_name.upper()} ERROR ANALYSIS ==========")

    loaders = create_data_loaders(dataset_name)
    test_dataset = loaders["test"].dataset
    test_loader = loaders["test"]

    model = create_resnet18(
        num_classes=2,
        pretrained=False
    ).to(device)

    checkpoint_path = (
        Path("models") / dataset_name / "best_model.pth"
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

    class_names = (
        ["benign", "adenocarcinoma"]
        if dataset_name == "colon"
        else ["normal", "polyp"]
    )

    errors = []
    correct = 0
    total = 0
    sample_index = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)

            confidences, predictions = probabilities.max(dim=1)

            for i in range(len(labels)):

                actual = labels[i].item()
                predicted = predictions[i].item()
                confidence = confidences[i].item()

                image_path = str(
                    test_dataset.samples[sample_index][0]
                )

                total += 1

                if actual == predicted:
                    correct += 1
                else:
                    errors.append({
                        "image": image_path,
                        "actual_label": class_names[actual],
                        "predicted_label": class_names[predicted],
                        "confidence": round(confidence * 100, 2)
                    })

                sample_index += 1

    output_path = (
        Path("outputs") / "reports" /
        f"{dataset_name}_misclassified.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [
            "image",
            "actual_label",
            "predicted_label",
            "confidence"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(errors)

    print("\nTotal test images:", total)
    print("Correct predictions:", correct)
    print("Misclassified images:", len(errors))

    print("\nMisclassified cases:")

    for index, error in enumerate(errors, start=1):

        print(f"\nCase {index}")
        print("Image:", error["image"])
        print("Actual:", error["actual_label"])
        print("Predicted:", error["predicted_label"])
        print("Confidence:", str(error["confidence"]) + "%")

    print("\nError analysis saved to:", output_path)


if __name__ == "__main__":

    analyze_errors("colon")
