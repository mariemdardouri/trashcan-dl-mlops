from fastapi.testclient import TestClient
import api.main as main


client = TestClient(main.app)


def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "online"


def test_get_images(monkeypatch, tmp_path):
    # Create temporary images
    (tmp_path / "image1.jpg").write_bytes(b"fake image")
    (tmp_path / "image2.png").write_bytes(b"fake image")
    (tmp_path / "notes.txt").write_text("not an image")

    monkeypatch.setattr(main, "IMAGE_DIR", tmp_path)

    response = client.get("/api/images")

    assert response.status_code == 200
    assert response.json()["total"] == 2


def test_get_images_directory_missing(monkeypatch, tmp_path):
    missing_dir = tmp_path / "missing"

    monkeypatch.setattr(main, "IMAGE_DIR", missing_dir)

    response = client.get("/api/images")

    assert response.status_code == 500


def test_get_image_success(monkeypatch, tmp_path):
    image = tmp_path / "test.jpg"
    image.write_bytes(b"fake image")

    monkeypatch.setattr(main, "IMAGE_DIR", tmp_path)

    response = client.get("/api/images/test.jpg")

    assert response.status_code == 200
    assert response.content == b"fake image"


def test_get_image_invalid_format():
    response = client.get("/api/images/document.txt")

    assert response.status_code == 400


def test_get_image_not_found(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "IMAGE_DIR", tmp_path)

    response = client.get("/api/images/missing.jpg")

    assert response.status_code == 404


def test_get_result_invalid_format():
    response = client.get("/api/results/result.png")

    assert response.status_code == 400


def test_get_result_not_found(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path)

    response = client.get("/api/results/missing_result.jpg")

    assert response.status_code == 404


def test_detect_objects_success(monkeypatch, tmp_path):
    # Create a fake input image and fake annotated result
    image = tmp_path / "test.jpg"
    image.write_bytes(b"fake image")

    output = tmp_path / "test_result.jpg"
    output.write_bytes(b"fake annotated image")

    monkeypatch.setattr(main, "IMAGE_DIR", tmp_path)
    monkeypatch.setattr(main, "run_detection", lambda path: {
        "image": "test.jpg",
        "selected_model": "RF-DETR Small Exp9",
        "fallback_used": False,
        "detection_count": 1,
        "detections": [{
            "class_id": 1,
            "class_name": "trash_plastic",
            "confidence": 0.95,
            "box": [10, 20, 100, 120]
        }],
        "annotated_image": str(output)
    })

    response = client.post("/api/detect/test.jpg")

    assert response.status_code == 200
    assert response.json()["selected_model"] == "RF-DETR Small Exp9"
    assert response.json()["detection_count"] == 1
    assert response.json()["detections"][0]["class_name"] == "trash_plastic"


def test_detect_objects_image_not_found(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "IMAGE_DIR", tmp_path)

    response = client.post("/api/detect/missing.jpg")

    assert response.status_code == 404


def test_detect_upload_success(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(main, "run_detection", lambda path: {
        "image": path.name,
        "selected_model": "RF-DETR Small Exp9",
        "fallback_used": False,
        "detection_count": 0,
        "detections": [],
        "annotated_image": "uploaded_result.jpg"
    })

    response = client.post(
        "/api/detect-upload",
        files={"file": ("underwater.jpg", b"fake image", "image/jpeg")}
    )

    assert response.status_code == 200
    assert response.json()["detection_count"] == 0


def test_detect_upload_invalid_format():
    response = client.post(
        "/api/detect-upload",
        files={"file": ("document.txt", b"hello", "text/plain")}
    )

    assert response.status_code == 400