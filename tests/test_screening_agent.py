
from pathlib import Path

import pytest
from PIL import Image

from src.agent.screening_agent import ScreeningAgent


class DummyModelManager:

    def __init__(self, confidence=90.0):
        self.confidence = confidence

    def predict(self, image_path, selected_type):
        return {
            "dataset": selected_type,
            "prediction": "benign",
            "confidence": self.confidence,
            "probabilities": {
                "benign": 99.0,
                "adenocarcinoma": 1.0
            }
        }


@pytest.fixture
def valid_image(tmp_path):
    image_path = tmp_path / "test_image.png"
    Image.new("RGB", (100, 100), color="white").save(image_path)
    return image_path


def test_agent_initialization():
    agent = ScreeningAgent(
        model_manager=DummyModelManager()
    )

    assert agent.confidence_threshold == 70.0


def test_invalid_confidence_threshold():
    with pytest.raises(ValueError):
        ScreeningAgent(
            model_manager=DummyModelManager(),
            confidence_threshold=150
        )


def test_unsupported_image_type(valid_image):
    agent = ScreeningAgent(
        model_manager=DummyModelManager()
    )

    with pytest.raises(ValueError, match="Unsupported image type"):
        agent.analyze_image(valid_image, "unknown")


def test_missing_image():
    agent = ScreeningAgent(
        model_manager=DummyModelManager()
    )

    with pytest.raises(FileNotFoundError):
        agent.analyze_image("missing_image.jpg", "colon")


def test_corrupted_image(tmp_path):
    corrupted_image = tmp_path / "corrupted.jpg"
    corrupted_image.write_text("Not a real image.")

    agent = ScreeningAgent(
        model_manager=DummyModelManager()
    )

    with pytest.raises(ValueError, match="Invalid or unreadable image"):
        agent.analyze_image(corrupted_image, "colon")


@pytest.mark.parametrize(
    "confidence, expected_decision",
    [
        (69.99, "uncertain_prediction"),
        (70.00, "prediction_ready_for_review"),
        (70.01, "prediction_ready_for_review")
    ]
)
def test_confidence_decision(
    valid_image,
    confidence,
    expected_decision
):
    agent = ScreeningAgent(
        model_manager=DummyModelManager(confidence)
    )

    report = agent.analyze_image(valid_image, "colon")

    assert report["agent_decision"] == expected_decision
    assert report["human_review_required"] is True


@pytest.mark.parametrize(
    "confidence",
    [
        "high",
        True,
        False,
        105,
        -5
    ]
)
def test_invalid_confidence(valid_image, confidence):
    agent = ScreeningAgent(
        model_manager=DummyModelManager(confidence)
    )

    with pytest.raises(ValueError):
        agent.analyze_image(valid_image, "colon")


def test_report_contains_required_fields(valid_image):
    agent = ScreeningAgent(
        model_manager=DummyModelManager(90.0)
    )

    report = agent.analyze_image(valid_image, "colon")

    assert report["project"] == "ColoVision AI"
    assert report["model_used"] == "ColonCare"
    assert report["confidence_percent"] == 90.0
    assert report["human_review_required"] is True
    assert "disclaimer" in report

@pytest.mark.parametrize(
    "image_type, expected_model",
    [
        ("colon", "colon"),
        ("colon tissue", "colon"),
        ("histopathology", "colon"),
        ("endoscopy", "endoscopy"),
        ("colonoscopy", "endoscopy")
    ]
)
def test_agent_routes_to_correct_model(
    valid_image,
    image_type,
    expected_model
):

    class RecordingModelManager:

        def __init__(self):
            self.received_type = None

        def predict(self, image_path, selected_type):
            self.received_type = selected_type

            return {
                "prediction": "benign",
                "confidence": 90.0,
                "probabilities": {
                    "benign": 99.0,
                    "adenocarcinoma": 1.0
                }
            }

    model_manager = RecordingModelManager()

    agent = ScreeningAgent(
        model_manager=model_manager
    )

    agent.analyze_image(valid_image, image_type)

    assert model_manager.received_type == expected_model
