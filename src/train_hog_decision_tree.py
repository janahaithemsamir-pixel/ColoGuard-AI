
import argparse
import itertools
import json
from pathlib import Path

import joblib
import numpy as np

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)

from src.train_hog_svm import (
    PROJECT_ROOT,
    IMAGE_SIZE,
    RANDOM_SEED,
    HOG_SETTINGS,
    DATASETS,
    load_split,
    calculate_metrics
)


# ============================================================
# 1. HYPERPARAMETER CONFIGURATION
# ============================================================

PARAM_GRID = {
    "criterion": ["gini", "entropy"],
    "max_depth": [5, 10, 20, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 5]
}


def create_model(params):

    return DecisionTreeClassifier(
        **params,
        class_weight="balanced",
        random_state=RANDOM_SEED
    )


# ============================================================
# 2. TRAIN AND EVALUATE ONE DATASET
# ============================================================

def train_dataset(dataset_name):

    class_names = DATASETS[dataset_name]["class_names"]

    class_to_idx = {
        name: index
        for index, name in enumerate(class_names)
    }

    print("\n" + "=" * 60)
    print(f"HOG + DECISION TREE: {dataset_name.upper()}")
    print("=" * 60)

    # Load the existing dataset splits.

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
    # Hyperparameter selection using validation macro F1.
    # --------------------------------------------------------

    parameter_names = list(PARAM_GRID.keys())

    configurations = list(
        itertools.product(
            *[PARAM_GRID[name] for name in parameter_names]
        )
    )

    best_params = None
    best_val_f1 = -1.0
    tuning_results = []

    print("\nTotal configurations:", len(configurations))

    for number, values in enumerate(configurations, start=1):

        params = dict(zip(parameter_names, values))

        model = create_model(params)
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

        result = {
            "parameters": params,
            "validation_accuracy": float(val_accuracy),
            "validation_macro_f1": float(val_f1)
        }

        tuning_results.append(result)

        print(
            f"[{number}/{len(configurations)}] "
            f"F1={val_f1:.4f}, "
            f"Accuracy={val_accuracy:.4f}, "
            f"Parameters={params}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = float(val_f1)
            best_params = params.copy()

    print("\nSelected parameters:", best_params)
    print("Best validation macro F1:", best_val_f1)

    # --------------------------------------------------------
    # Refit using training + validation.
    # --------------------------------------------------------

    X_train_val = np.concatenate(
        [X_train, X_val],
        axis=0
    )

    y_train_val = np.concatenate(
        [y_train, y_val],
        axis=0
    )

    print("\nFinal training images:", len(X_train_val))

    final_model = create_model(best_params)
    final_model.fit(X_train_val, y_train_val)

    # --------------------------------------------------------
    # Independent test evaluation.
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Save model and report.
    # --------------------------------------------------------

    model_directory = (
        PROJECT_ROOT / "models" / "hog_decision_tree"
    )

    report_directory = (
        PROJECT_ROOT / "outputs" / "reports"
    )

    model_directory.mkdir(parents=True, exist_ok=True)
    report_directory.mkdir(parents=True, exist_ok=True)

    model_path = (
        model_directory /
        f"{dataset_name}_hog_decision_tree.joblib"
    )

    report_path = (
        report_directory /
        f"{dataset_name}_hog_decision_tree_test_results.json"
    )

    joblib.dump(final_model, model_path)

    results = {
        "dataset": dataset_name,
        "model": "HOG + Decision Tree",
        "class_names": class_names,
        "image_size": list(IMAGE_SIZE),
        "hog_settings": HOG_SETTINGS,
        "parameter_grid": PARAM_GRID,
        "best_parameters": best_params,
        "best_validation_macro_f1": best_val_f1,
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

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nSaved model:", model_path)
    print("Saved report:", report_path)
    print("\nFinished:", dataset_name)


# ============================================================
# 3. MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Train HOG + Decision Tree models."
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
