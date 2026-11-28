import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "training_curves"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


DATASETS = {
    "colon": {
        "name": "ColonCare AI",
        "history": PROJECT_ROOT / "outputs" / "reports" / "colon_grouped_training_history.json",
    },
    "endoscopy": {
        "name": "EndoGuard AI",
        "history": PROJECT_ROOT / "outputs" / "reports" / "endoscopy_training_history.json",
    },
}


def load_history(history_path):
    if not history_path.exists():
        raise FileNotFoundError(
            f"Training history not found: {history_path}"
        )

    with open(history_path, "r", encoding="utf-8") as file:
        history = json.load(file)

    required_keys = [
        "train_loss",
        "validation_loss",
        "train_accuracy",
        "validation_accuracy",
    ]

    for key in required_keys:
        if key not in history:
            raise ValueError(
                f"Missing '{key}' in {history_path.name}"
            )

    lengths = [len(history[key]) for key in required_keys]

    if not lengths[0] or len(set(lengths)) != 1:
        raise ValueError(
            f"Invalid metric lengths in {history_path.name}: {lengths}"
        )

    return history


def create_training_curves(dataset_name, history):
    display_name = DATASETS[dataset_name]["name"]

    epochs = range(1, len(history["train_loss"]) + 1)

    train_loss = history["train_loss"]
    validation_loss = history["validation_loss"]

    train_accuracy = [
        value * 100 for value in history["train_accuracy"]
    ]

    validation_accuracy = [
        value * 100 for value in history["validation_accuracy"]
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curves
    axes[0].plot(
        epochs,
        train_loss,
        marker="o",
        label="Training Loss"
    )

    axes[0].plot(
        epochs,
        validation_loss,
        marker="o",
        label="Validation Loss"
    )

    axes[0].set_title(f"{display_name} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_xticks(list(epochs))
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy curves
    axes[1].plot(
        epochs,
        train_accuracy,
        marker="o",
        label="Training Accuracy"
    )

    axes[1].plot(
        epochs,
        validation_accuracy,
        marker="o",
        label="Validation Accuracy"
    )

    axes[1].set_title(f"{display_name} - Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 105)
    axes[1].set_xticks(list(epochs))
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(
        f"{display_name} - Training History",
        fontsize=14
    )

    fig.tight_layout()

    output_path = OUTPUT_DIR / f"{dataset_name}_training_curves.png"

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\n{display_name}")
    print(f"Epochs: {len(train_loss)}")
    print(f"Plot saved: {output_path}")


def main():
    for dataset_name, config in DATASETS.items():
        print("\n" + "=" * 55)
        print(f"Processing {config['name']}")
        print("=" * 55)

        history = load_history(config["history"])

        create_training_curves(
            dataset_name,
            history
        )

    print("\nAll training curves generated successfully.")


if __name__ == "__main__":
    main()
