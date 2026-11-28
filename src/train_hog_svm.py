
import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np

from PIL import Image
from skimage.feature import hog

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_SIZE = (128, 128)
RANDOM_SEED = 42

HOG_SETTINGS = {
    "orientations": 9,
    "pixels_per_cell": (16, 16),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys"
}

C_VALUES = [0.01, 0.1, 1.0, 10.0]

DATASETS = {
    "colon": {
        "split_file": "outputs/splits/colon_split_grouped.csv",
        "class_names": ["benign", "adenocarcinoma"]
    },
    "endoscopy": {
        "split_file": "outputs/splits/endoscopy_split.csv",
        "class_names": ["normal", "polyp"]
    }
}


# ============================================================
# 2. LOAD IMAGE FEATURES
# ============================================================

def extract_hog_features(image_path):
    """
    Load an image, convert it to grayscale,
    resize it, and extract HOG features.
    """

    with Image.open(image_path) as image:
        image = image.convert("L")

        image = image.resize(
            IMAGE_SIZE,
            Image.Resampling.LANCZOS
        )

        image_array = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

    features = hog(
        image_array,
        orientations=HOG_SETTINGS["orientations"],
        pixels_per_cell=HOG_SETTINGS["pixels_per_cell"],
        cells_per_block=HOG_SETTINGS["cells_per_block"],
        block_norm=HOG_SETTINGS["block_norm"],
        feature_vector=True
    )

    return features.astype(np.float32)


# ============================================================
# 3. READ THE EXISTING DATASET SPLIT
# ============================================================

def load_split(dataset_name, split_name, class_to_idx):

    split_file = (
        PROJECT_ROOT / DATASETS[dataset_name]["split_file"]
    )

    if not split_file.is_file():
        raise FileNotFoundError(
            f"Split file not found: {split_file}"
        )

    features = []
    labels = []

    print(f"\nLoading {dataset_name}: {split_name}")

    with split_file.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "image_path",
            "class_label",
            "split"
        }

        if not required_columns.issubset(
            reader.fieldnames or []
        ):
            raise ValueError(
                f"Missing required CSV columns in {split_file}"
            )

        for row in reader:

            if row["split"] != split_name:
                continue

            label_name = row["class_label"]

            if label_name not in class_to_idx:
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

            image_features = extract_hog_features(image_path)

            features.append(image_features)
            labels.append(class_to_idx[label_name])

            if len(features) % 500 == 0:
                print(
                    f"Processed {len(features)} images..."
                )

    if not features:
        raise ValueError(
            f"No images found for split: {split_name}"
        )

    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)

    print("Images:", len(X))
    print("Feature shape:", X.shape)
    print("Class counts:", np.bincount(y, minlength=2))

    if len(np.unique(y)) != 2:
        raise ValueError(
            f"Both classes must exist in the {split_name} split."
        )

    return X, y


# ============================================================
# 4. CREATE THE HOG + SVM PIPELINE
# ============================================================

def create_pipeline(c_value):

    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "svm",
            LinearSVC(
                C=c_value,
                class_weight="balanced",
                random_state=RANDOM_SEED,
                max_iter=20000,
                dual="auto"
            )
        )
    ])


# ============================================================
# 5. EVALUATE THE MODEL
# ============================================================

def calculate_metrics(model, X_test, y_test, class_names):

    predictions = model.predict(X_test)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    return {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report
    }


# ============================================================
# 6. TRAIN AND SELECT THE BEST SVM
# ============================================================

def train_dataset(dataset_name):

    class_names = DATASETS[dataset_name]["class_names"]

    class_to_idx = {
        class_name: index
        for index, class_name in enumerate(class_names)
    }

    print("\n" + "=" * 60)
    print(f"HOG + SVM TRAINING: {dataset_name.upper()}")
    print("=" * 60)

    # Load the three existing splits.

    X_train, y_train = load_split(
        dataset_name, "train", class_to_idx
    )

    X_val, y_val = load_split(
        dataset_name, "validation", class_to_idx
    )

    X_test, y_test = load_split(
        dataset_name, "test", class_to_idx
    )

    # --------------------------------------------------------
    # Select C using validation data.
    # The test set is not used during model selection.
    # --------------------------------------------------------

    best_c = None
    best_val_f1 = -1.0
    tuning_results = []

    print("\n========== SVM PARAMETER SELECTION ==========")

    for c_value in C_VALUES:

        print(f"\nTraining Linear SVM with C = {c_value}")

        model = create_pipeline(c_value)
        model.fit(X_train, y_train)

        val_predictions = model.predict(X_val)

        _, _, val_f1, _ = precision_recall_fscore_support(
            y_val,
            val_predictions,
            average="macro",
            zero_division=0
        )

        val_accuracy = accuracy_score(
            y_val,
            val_predictions
        )

        tuning_results.append({
            "C": c_value,
            "validation_accuracy": float(val_accuracy),
            "validation_macro_f1": float(val_f1)
        })

        print(f"Validation accuracy: {val_accuracy:.4f}")
        print(f"Validation macro F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_c = c_value

    print("\nSelected C:", best_c)
    print("Best validation macro F1:", best_val_f1)

    # --------------------------------------------------------
    # Refit using training + validation data.
    # Evaluate the final model on the test set only once.
    # --------------------------------------------------------

    X_train_val = np.concatenate(
        [X_train, X_val],
        axis=0
    )

    y_train_val = np.concatenate(
        [y_train, y_val],
        axis=0
    )

    print("\n========== FINAL MODEL TRAINING ==========")
    print("Training + validation images:", len(X_train_val))

    final_model = create_pipeline(best_c)
    final_model.fit(X_train_val, y_train_val)

    print("\n========== FINAL TEST EVALUATION ==========")

    metrics = calculate_metrics(
        final_model,
        X_test,
        y_test,
        class_names
    )

    print(f"Test accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro precision: {metrics['macro_precision']:.4f}")
    print(f"Macro recall: {metrics['macro_recall']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")

    print("\nConfusion matrix:")
    print(np.array(metrics["confusion_matrix"]))

    print("\nClassification report:")

    for class_name in class_names:
        print(
            class_name,
            metrics["classification_report"][class_name]
        )

    # --------------------------------------------------------
    # Save model and evaluation report.
    # --------------------------------------------------------

    model_directory = PROJECT_ROOT / "models" / "hog_svm"
    report_directory = PROJECT_ROOT / "outputs" / "reports"

    model_directory.mkdir(parents=True, exist_ok=True)
    report_directory.mkdir(parents=True, exist_ok=True)

    model_path = (
        model_directory / f"{dataset_name}_hog_svm.joblib"
    )

    report_path = (
        report_directory /
        f"{dataset_name}_hog_svm_test_results.json"
    )

    joblib.dump(final_model, model_path)

    results = {
        "dataset": dataset_name,
        "model": "HOG + Linear SVM",
        "class_names": class_names,
        "image_size": list(IMAGE_SIZE),
        "hog_settings": HOG_SETTINGS,
        "selected_C": best_c,
        "validation_tuning": tuning_results,
        "train_images": len(X_train),
        "validation_images": len(X_val),
        "final_training_images": len(X_train_val),
        "test_images": len(X_test),
        "test_metrics": metrics,
        "model_path": str(
            model_path.relative_to(PROJECT_ROOT)
        )
    }

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    print("\n========== SAVED FILES ==========")
    print("Model:", model_path)
    print("Report:", report_path)

    print("\nFinished:", dataset_name)


# ============================================================
# 7. MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Train HOG + Linear SVM models."
    )

    parser.add_argument(
        "--dataset",
        choices=["colon", "endoscopy", "both"],
        default="both"
    )

    args = parser.parse_args()

    if args.dataset == "both":
        train_dataset("colon")
        train_dataset("endoscopy")
    else:
        train_dataset(args.dataset)


if __name__ == "__main__":
    main()
