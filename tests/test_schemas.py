import pytest
from pydantic import ValidationError

from api.schemas import Detection, DetectionResponse


def test_detection_schema_valid():
    detection = Detection(
        class_id=1,
        class_name="trash_plastic",
        confidence=0.95,
        box=[10, 20, 100, 120]
    )

    assert detection.class_id == 1
    assert detection.class_name == "trash_plastic"
    assert detection.confidence == 0.95


def test_detection_schema_invalid():
    with pytest.raises(ValidationError):
        Detection(
            class_name="trash_plastic",
            confidence=0.95,
            box=[10, 20, 100, 120]
        )


def test_detection_response_valid():
    response = DetectionResponse(
        image="test.jpg",
        selected_model="RF-DETR Small Exp9",
        fallback_used=False,
        detection_count=1,
        detections=[
            {
                "class_id": 1,
                "class_name": "trash_plastic",
                "confidence": 0.95,
                "box": [10, 20, 100, 120]
            }
        ],
        annotated_image_url="/api/results/test_result.jpg"
    )

    assert response.detection_count == 1
    assert len(response.detections) == 1


def test_detection_response_missing_field():
    with pytest.raises(ValidationError):
        DetectionResponse(
            image="test.jpg",
            selected_model="YOLO11n Exp6",
            fallback_used=True,
            detection_count=0,
            detections=[]
        )