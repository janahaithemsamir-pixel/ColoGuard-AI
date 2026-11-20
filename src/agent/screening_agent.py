
from datetime import datetime
from pathlib import Path

from PIL import Image

from src.agent.model_manager import ModelManager


class ScreeningAgent:

    def __init__(
        self,
        model_manager=None,
        confidence_threshold=70.0
    ):

        if not 0 <= confidence_threshold <= 100:
            raise ValueError(
                "Confidence threshold must be between 0 and 100."
            )

        self.model_manager = (
            model_manager
            if model_manager is not None
            else ModelManager()
        )

        self.confidence_threshold = confidence_threshold

        self.image_types = {
            "colon": "colon",
            "colon tissue": "colon",
            "histopathology": "colon",
            "endoscopy": "endoscopy",
            "colonoscopy": "endoscopy"
        }

    def validate_image(self, image_path):

        if not image_path:
            raise ValueError("Please provide an image path.")

        try:
            image_path = Path(image_path)

        except TypeError as error:
            raise ValueError(
                "Invalid image path."
            ) from error

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        try:
            with Image.open(image_path) as image:
                image.verify()

        except Exception as error:
            raise ValueError(
                f"Invalid or unreadable image: {error}"
            ) from error

        return image_path

    def analyze_image(self, image_path, image_type):

        if not isinstance(image_type, str):
            raise ValueError(
                "Image type must be 'colon' or 'endoscopy'."
            )

        selected_type = image_type.strip().lower()

        if selected_type not in self.image_types:
            raise ValueError(
                "Unsupported image type. "
                "Choose 'colon' or 'endoscopy'."
            )

        selected_type = self.image_types[selected_type]

        image_path = self.validate_image(image_path)

        # Agent routes the image to the correct model.
        prediction_result = self.model_manager.predict(
            image_path,
            selected_type
        )

        confidence = prediction_result["confidence"]

        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError(
                "Model returned an invalid confidence value."
            )

        if not 0 <= confidence <= 100:
            raise ValueError(
                "Model confidence must be between 0 and 100."
            )

        # Agent applies its confidence decision rule.
        if confidence < self.confidence_threshold:

            confidence_status = "low_confidence"
            agent_decision = "uncertain_prediction"

            review_message = (
                "The prediction has low confidence. "
                "Professional human review is required."
            )

        else:

            confidence_status = "prediction_generated"
            agent_decision = "prediction_ready_for_review"

            review_message = (
                "A model prediction was generated. "
                "Professional human review is still required."
            )

        # Human review is always required.
        report = {
            "project": "ColoVision AI",

            "generated_at": datetime.now().astimezone().isoformat(
                timespec="seconds"
            ),

            "image_name": image_path.name,

            "image_type": selected_type,

            "model_used": (
                "ColonCare"
                if selected_type == "colon"
                else "EndoGuard"
            ),

            "prediction": prediction_result["prediction"],

            "confidence_percent": confidence,

            "class_probabilities_percent": (
                prediction_result["probabilities"]
            ),

            "confidence_status": confidence_status,

            "agent_decision": agent_decision,

            "human_review_required": True,

            "review_message": review_message,

            "disclaimer": (
                "Educational research prototype only. "
                "This system is not a medical diagnostic device. "
                "Predictions are not medical diagnoses and "
                "must be reviewed by a qualified professional."
            )
        }

        return report
