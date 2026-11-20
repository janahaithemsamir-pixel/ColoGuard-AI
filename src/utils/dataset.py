import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


# Class mappings for our two models
COLON_CLASS_TO_IDX = {
    "benign": 0,
    "adenocarcinoma": 1
}

ENDOSCOPY_CLASS_TO_IDX = {
    "normal": 0,
    "polyp": 1
}


class MedicalImageDataset(Dataset):

    def __init__(
        self,
        manifest_path,
        split,
        class_to_idx,
        transform=None
    ):

        self.transform = transform
        self.class_to_idx = class_to_idx

        # Find the main project directory
        self.project_root = Path(__file__).resolve().parents[2]

        # Locate the CSV manifest
        manifest_path = Path(manifest_path)

        if not manifest_path.is_absolute():
            manifest_path = self.project_root / manifest_path

        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {manifest_path}"
            )

        if split not in ("train", "validation", "test"):
            raise ValueError(f"Invalid split: {split}")

        self.samples = []

        # Read the CSV file
        with manifest_path.open(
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

            if not required_columns.issubset(reader.fieldnames or []):
                raise ValueError(
                    "Manifest is missing required columns."
                )

            for row in reader:

                # Keep only the requested split
                if row["split"] != split:
                    continue

                label_name = row["class_label"]

                if label_name not in self.class_to_idx:
                    raise ValueError(
                        f"Unknown class label: {label_name}"
                    )

                image_path = Path(row["image_path"])

                if not image_path.is_absolute():
                    image_path = self.project_root / image_path

                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"Image not found: {image_path}"
                    )

                label = self.class_to_idx[label_name]

                self.samples.append((image_path, label))

        if not self.samples:
            raise ValueError(
                f"No images found for split: {split}"
            )

        print(
            f"Loaded {len(self.samples)} images "
            f"for {split} split."
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        # Open image and convert it to RGB
        with Image.open(image_path) as image:
            image = image.convert("RGB")

        # Apply image transformations if provided
        if self.transform is not None:
            image = self.transform(image)

        return image, label
