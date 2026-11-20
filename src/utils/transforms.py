from torchvision import transforms


# ImageNet normalization values
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(dataset_name, split):

    if split not in ("train", "validation", "test"):
        raise ValueError(f"Invalid split: {split}")

    if dataset_name not in ("colon", "endoscopy"):
        raise ValueError(f"Unknown dataset: {dataset_name}")

    transform_list = [
        transforms.Resize((224, 224))
    ]

    # Apply augmentation only to training images
    if split == "train":

        transform_list.append(
            transforms.RandomHorizontalFlip(p=0.5)
        )

        if dataset_name == "colon":
            transform_list.append(
                transforms.RandomVerticalFlip(p=0.5)
            )

    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])

    return transforms.Compose(transform_list)
