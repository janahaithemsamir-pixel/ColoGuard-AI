
from pathlib import Path
import re

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

SPLIT_FILE = ROOT / "outputs" / "splits" / "colon_split.csv"
GROUP_FILE = ROOT / "lc25000_image_groups.csv"

OUTPUT_FILE = ROOT / "outputs" / "splits" / "colon_split_grouped.csv"

RANDOM_STATE = 42


# --------------------------------------------------
# 2. Load existing files
# --------------------------------------------------

print("Loading files...")

splits = pd.read_csv(SPLIT_FILE)
groups = pd.read_csv(GROUP_FILE)

print("Original split rows:", len(splits))
print("Group CSV rows:", len(groups))


# --------------------------------------------------
# 3. Identify the label column
# --------------------------------------------------

label_candidates = ["label", "class_label", "class", "target"]

label_column = next(
    (column for column in label_candidates if column in splits.columns),
    None
)

if label_column is None:
    raise ValueError(
        "Could not identify the label column. "
        f"Available columns: {list(splits.columns)}"
    )

required_columns = {"image_path", "split"}

if not required_columns.issubset(splits.columns):
    raise ValueError(
        f"Missing required columns: {required_columns - set(splits.columns)}"
    )

if not {"stem", "label", "group_id"}.issubset(groups.columns):
    raise ValueError("The group CSV does not contain the expected columns.")


# --------------------------------------------------
# 4. Extract original image identifiers
# --------------------------------------------------

splits["original_id"] = (
    splits["image_path"]
    .astype(str)
    .str.lower()
    .str.extract(r"(colonca\d+|colonn\d+)", expand=False)
)

groups["original_id"] = (
    groups["stem"]
    .astype(str)
    .str.lower()
)

if splits["original_id"].isna().any():
    raise ValueError("Some image identifiers could not be extracted.")

if groups["original_id"].duplicated().any():
    raise ValueError("Duplicate identifiers found in the group CSV.")


# --------------------------------------------------
# 5. Match images with their original-tile groups
# --------------------------------------------------

groups = groups.rename(
    columns={
        "label": "original_tile_label",
        "group_id": "original_tile_group_id"
    }
)

matched = splits.merge(
    groups[
        [
            "original_id",
            "original_tile_label",
            "original_tile_group_id"
        ]
    ],
    on="original_id",
    how="left",
    validate="one_to_one"
)

if matched["original_tile_group_id"].isna().any():
    raise ValueError("Some images could not be matched to an original group.")

if len(matched) != len(splits):
    raise ValueError("The number of rows changed during matching.")

# Check that every original tile group belongs to one class.
if (
    matched.groupby("original_tile_group_id")[label_column]
    .nunique()
    .gt(1)
    .any()
):
    raise ValueError("An original tile group contains multiple classes.")

print("\nAll images successfully matched.")
print("Matched images:", len(matched))
print(
    "Unique original-tile groups:",
    matched["original_tile_group_id"].nunique()
)


# --------------------------------------------------
# 6. Create group-aware train/validation/test splits
# --------------------------------------------------

matched["new_split"] = None

for class_name in sorted(matched[label_column].unique()):

    class_data = matched[
        matched[label_column] == class_name
    ].copy()

    unique_groups = class_data["original_tile_group_id"].nunique()

    if unique_groups < 4:
        raise ValueError(
            f"Not enough original groups for class: {class_name}"
        )

    # First: reserve approximately 15% of groups for testing.
    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=RANDOM_STATE
    )

    train_val_indices, test_indices = next(
        first_split.split(
            class_data,
            groups=class_data["original_tile_group_id"]
        )
    )

    train_val = class_data.iloc[train_val_indices]
    test = class_data.iloc[test_indices]

    # Second: reserve approximately 15% of all groups for validation.
    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.1764705882,
        random_state=RANDOM_STATE
    )

    train_indices, val_indices = next(
        second_split.split(
            train_val,
            groups=train_val["original_tile_group_id"]
        )
    )

    train = train_val.iloc[train_indices]
    validation = train_val.iloc[val_indices]

    matched.loc[train.index, "new_split"] = "train"
    matched.loc[validation.index, "new_split"] = "validation"
    matched.loc[test.index, "new_split"] = "test"

    print(f"\nClass: {class_name}")
    print("Original groups:", unique_groups)
    print("Train images:", len(train))
    print("Validation images:", len(validation))
    print("Test images:", len(test))


# --------------------------------------------------
# 7. Verify zero original-group overlap
# --------------------------------------------------

print("\n========== FINAL VERIFICATION ==========")

group_counts = matched.groupby(
    "original_tile_group_id"
)["new_split"].nunique()

crossing_groups = (group_counts > 1).sum()

print("Groups appearing in multiple splits:", crossing_groups)

if crossing_groups != 0:
    raise ValueError("Group leakage detected in the new split!")

print("\nImage counts:")
print(matched["new_split"].value_counts())

print("\nImage percentages:")
print(
    (matched["new_split"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nClass distribution:")
print(
    pd.crosstab(
        matched[label_column],
        matched["new_split"]
    )
)

print("\nOriginal-tile groups per split:")
print(
    matched.groupby("new_split")["original_tile_group_id"]
    .nunique()
)


# --------------------------------------------------
# 8. Save a separate manifest
# --------------------------------------------------

matched["split"] = matched["new_split"]

matched = matched.drop(columns=["new_split"])

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

matched.to_csv(OUTPUT_FILE, index=False)

print("\nSUCCESS!")
print("New split saved to:")
print(OUTPUT_FILE)

print("\nOriginal split was NOT modified.")
