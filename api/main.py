
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from api.schemas import DetectionResponse
from uuid import uuid4
from fastapi import UploadFile, File
import shutil


# ==========================================
# 1. PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_DIR / "reports" / "predictions" / "api"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_detection(image_path):
    from api.inference import run_detection as inference_run_detection
    return inference_run_detection(image_path)

IMAGE_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "trashcan_yolo_corrected"
    / "images"
    / "val"
)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ==========================================
# 2. FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="TrashCan AI Detection API",
    description="Underwater waste detection using RF-DETR and YOLO.",
    version="1.0.0"
)


# Allow React frontend to communicate with FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# 3. HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "TrashCan AI Detection API is running",
        "status": "online"
    }


# ==========================================
# 4. LIST VALIDATION IMAGES
# ==========================================

@app.get("/api/images")
def get_images():

    if not IMAGE_DIR.exists():
        raise HTTPException(
            status_code=500,
            detail="Validation image directory not found."
        )

    images = []

    for image_path in sorted(IMAGE_DIR.iterdir()):

        if image_path.is_file() and image_path.suffix.lower() in ALLOWED_EXTENSIONS:

            images.append({
                "name": image_path.name,
                "url": f"/api/images/{image_path.name}"
            })

    return {
        "total": len(images),
        "images": images
    }


# ==========================================
# 5. DISPLAY ORIGINAL IMAGE
# ==========================================

@app.get("/api/images/{image_name}")
def get_image(image_name: str):

    if Path(image_name).name != image_name:
        raise HTTPException(status_code=400, detail="Invalid image name.")

    image_path = IMAGE_DIR / image_name

    if image_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Invalid image format.")

    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Image not found.")

    return FileResponse(image_path)


# ==========================================
# 6. AUTOMATIC OBJECT DETECTION
# ==========================================

@app.post(
    "/api/detect/{image_name}",
    response_model=DetectionResponse
)
def detect_objects(image_name: str):

    if Path(image_name).name != image_name:
        raise HTTPException(status_code=400, detail="Invalid image name.")

    image_path = IMAGE_DIR / image_name

    if image_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Invalid image format.")

    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Image not found.")

    try:

        result = run_detection(image_path)

        result_name = Path(result["annotated_image"]).name

        return {
            "image": result["image"],
            "selected_model": result["selected_model"],
            "fallback_used": result["fallback_used"],
            "detection_count": result["detection_count"],
            "detections": result["detections"],
            "annotated_image_url": f"/api/results/{result_name}"
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Detection failed: {str(error)}"
        )


# ==========================================
# 7. DISPLAY ANNOTATED RESULT
# ==========================================

@app.get("/api/results/{result_name}")
def get_result(result_name: str):

    if Path(result_name).name != result_name:
        raise HTTPException(status_code=400, detail="Invalid result name.")

    if not result_name.endswith("_result.jpg"):
        raise HTTPException(status_code=400, detail="Invalid result format.")

    result_path = OUTPUT_DIR / result_name

    if not result_path.is_file():
        raise HTTPException(status_code=404, detail="Result image not found.")

    return FileResponse(result_path, media_type="image/jpeg")


UPLOAD_DIR = PROJECT_DIR / "reports" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@app.post("/api/detect-upload", response_model=DetectionResponse)
async def detect_uploaded_image(file: UploadFile = File(...)):

    allowed_extensions = {".jpg", ".jpeg", ".png"}

    extension = Path(file.filename or "").suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are supported."
        )

    image_name = f"{uuid4().hex}{extension}"
    image_path = UPLOAD_DIR / image_name

    try:
        with image_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = run_detection(image_path)

        result_name = Path(result["annotated_image"]).name

        return {
            "image": file.filename,
            "selected_model": result["selected_model"],
            "fallback_used": result["fallback_used"],
            "detection_count": result["detection_count"],
            "detections": result["detections"],
            "annotated_image_url": f"/api/results/{result_name}"
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Detection failed: {str(error)}"
        )

    finally:
        await file.close()
