
from pathlib import Path

import torch
from PIL import Image

from src.models.classifier import create_resnet18
from src.utils.transforms import get_transforms
from src.utils.training_utils import get_device


class ModelManager:

    def __init__(self):

        self.device = get_device()

        self.models = {}

        self.class_names = {
            "colon": ["benign", "adenocarcinoma"],
            "endoscopy": ["normal", "polyp"]
        }

        self.load_models()

    def load_models(self):

        for dataset_name in ("colon", "endoscopy"):

            print(f"\nLoading {dataset_name} model...")

            model = create_resnet18(
                num_classes=2,
                pretrained=False
            ).to(self.device)

            checkpoint_filename = (
                "best_model_grouped.pth"
                if dataset_name == "colon"
                else "best_model.pth"
            )

            checkpoint_path = (
                Path("models") /
                dataset_name /
                checkpoint_filename
            )

            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Model checkpoint not found: {checkpoint_path}"
                )

            state_dict = torch.load(
                checkpoint_path,
                map_location=self.device,
                weights_only=True
            )

            model.load_state_dict(state_dict)
            model.eval()

            self.models[dataset_name] = model

            print(f"{dataset_name} model loaded successfully.")

    @torch.inference_mode()
    def predict(self, image_path, dataset_name):

        if dataset_name not in self.models:
            raise ValueError(
                "Image type must be 'colon' or 'endoscopy'."
            )

        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")

        except Exception as error:
            raise ValueError(
                f"Unable to read image: {error}"
            ) from error

        transform = get_transforms(
            dataset_name,
            "test"
        )

        image_tensor = transform(image).unsqueeze(0)
        image_tensor = image_tensor.to(self.device)

        model = self.models[dataset_name]

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]

        confidence, predicted_index = probabilities.max(dim=0)

        predicted_index = predicted_index.item()

        class_probabilities = {
            class_name: round(
                probabilities[index].item() * 100,
                2
            )
            for index, class_name in enumerate(
                self.class_names[dataset_name]
            )
        }

        return {
            "dataset": dataset_name,
            "prediction": self.class_names[dataset_name][predicted_index],
            "confidence": round(
                confidence.item() * 100,
                2
            ),
            "probabilities": class_probabilities
        }
