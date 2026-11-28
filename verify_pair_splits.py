
import csv
from pathlib import Path

ROOT = Path.cwd()

EXCLUDED_FILE = ROOT / "outputs/splits/excluded_exact_duplicates.csv"

DATASETS = [
    {
        "name": "ColonCare",
        "report": ROOT / "outputs/reports/colon_near_duplicates.csv",
        "manifest": ROOT / "outputs/splits/colon_split.csv",
        "mode": "basename",
    },
    {
        "name": "EndoGuard",
        "report": ROOT / "outputs/reports/endoscopy_near_duplicates.csv",
        "manifest": ROOT / "outputs/splits/endoscopy_split.csv",
        "mode": "path",
    },
]


def normalize(path):
    return str(path).replace("\\", "/").lower().lstrip("./")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def audit(dataset, excluded_rows):
    print(f"\n========== {dataset['name']} ==========")

    manifest = read_csv(dataset["manifest"])
    pairs = read_csv(dataset["report"])

    split_map = {}

    for row in manifest:
        path = normalize(row["image_path"])
        split_map[path] = row["split"]

        if dataset["mode"] == "basename":
            split_map[Path(path).name] = row["split"]

    # Map excluded duplicate images to the retained image's split.
    excluded_map = {}

    for row in excluded_rows:
        if row["dataset"] != dataset["name"]:
            continue

        excluded = normalize(row["excluded_path"])
        kept = normalize(row["kept_path"])

        if dataset["mode"] == "basename":
            excluded = Path(excluded).name
            kept = Path(kept).name

        kept_split = split_map.get(kept)

        if kept_split is not None:
            excluded_map[excluded] = kept_split

    same = 0
    different = 0
    missing = 0
    resolved_excluded = 0
    examples = []

    def find_split(path):
        path = normalize(path)

        if dataset["mode"] == "basename":
            key = Path(path).name
            if key in split_map:
                return split_map[key], False
            if key in excluded_map:
                return excluded_map[key], True
            return None, False

        if path in split_map:
            return split_map[path], False
        if path in excluded_map:
            return excluded_map[path], True

        # Match excluded images using shorter report paths.
        excluded_matches = [
            key for key in excluded_map
            if key.endswith("/" + path)
        ]

        if len(excluded_matches) == 1:
            return excluded_map[excluded_matches[0]], True

        # Allow a report path to match a manifest path suffix.

        # Allow a report path to match a manifest path suffix.
        matches = [
            key for key in split_map
            if key.endswith("/" + path) or key == path
        ]

        if len(matches) == 1:
            return split_map[matches[0]], False

        return None, False

    for pair in pairs:
        left_split, left_excluded = find_split(pair["image_1"])
        right_split, right_excluded = find_split(pair["image_2"])

        if left_split is None or right_split is None:
            missing += 1
            if len(examples) < 10:
                examples.append(
                    (pair["image_1"], pair["image_2"])
                )
        elif left_split == right_split:
            same += 1
            if left_excluded or right_excluded:
                resolved_excluded += 1
        else:
            different += 1
            if len(examples) < 10:
                examples.append(
                    (pair["image_1"], pair["image_2"],
                     left_split, right_split)
                )

    print("Reported pairs:", len(pairs))
    print("Same split:", same)
    print("Different splits:", different)
    print("Missing images:", missing)
    print("Pairs resolved using excluded duplicates:", resolved_excluded)

    if examples:
        print("\nExamples requiring investigation:")
        for item in examples:
            print(item)


excluded_rows = read_csv(EXCLUDED_FILE)

for dataset in DATASETS:
    audit(dataset, excluded_rows)
