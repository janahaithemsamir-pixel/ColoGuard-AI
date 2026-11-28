
from torch.utils.data import DataLoader

from src.utils.dataset import (
    MedicalImageDataset,
    COLON_CLASS_TO_IDX,
    ENDOSCOPY_CLASS_TO_IDX
)

from src.utils.transforms import get_transforms


BATCH_SIZE = 8


def create_data_loaders(dataset_name, manifest_override=None):

    if dataset_name == "colon":

        manifest = "outputs/splits/colon_split.csv"
        class_mapping = COLON_CLASS_TO_IDX

    elif dataset_name == "endoscopy":

        manifest = "outputs/splits/endoscopy_split.csv"
        class_mapping = ENDOSCOPY_CLASS_TO_IDX

    else:
        raise ValueError(
            f"Unknown dataset: {dataset_name}"
        )

    # Use a custom manifest when one is provided
    if manifest_override is not None:
        manifest = manifest_override

    loaders = {}

    for split in ("train", "validation", "test"):

        dataset = MedicalImageDataset(
            manifest_path=manifest,
            split=split,
            class_to_idx=class_mapping,
            transform=get_transforms(dataset_name, split)
        )

        loaders[split] = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=(split == "train"),
            num_workers=0,
            pin_memory=True
        )

    return loaders
