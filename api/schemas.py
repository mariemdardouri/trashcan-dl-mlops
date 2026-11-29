
from pydantic import BaseModel


class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    box: list[float]


class DetectionResponse(BaseModel):
    image: str
    selected_model: str
    fallback_used: bool
    detection_count: int
    detections: list[Detection]
    annotated_image_url: str
