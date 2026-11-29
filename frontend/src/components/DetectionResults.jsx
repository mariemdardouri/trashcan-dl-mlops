import { useState } from "react";
import { CheckCircle, ScanSearch, Download } from "lucide-react";

const API_URL = "";

function DetectionResults({ result }) {
  const [downloadError, setDownloadError] = useState("");

  async function handleDownload() {
    try {
      setDownloadError("");

      const response = await fetch(
        `${API_URL}${result.annotated_image_url}`
      );

      if (!response.ok) {
        throw new Error("Could not download the annotated image.");
      }

      const blob = await response.blob();
      const imageUrl = URL.createObjectURL(blob);

      const link = document.createElement("a");
      link.href = imageUrl;
      link.download =
        result.annotated_image_url.split("/").pop() ||
        "trashcan_detection.jpg";

      document.body.appendChild(link);
      link.click();
      link.remove();

      URL.revokeObjectURL(imageUrl);
    } catch (error) {
      setDownloadError(error.message);
    }
  }

  if (!result) {
    return (
      <div className="results-empty">
        <ScanSearch size={38} />
        <h3>No detection results yet</h3>
        <p>Select an image and click Detect to analyze it.</p>
      </div>
    );
  }

  return (
    <section className="results-section">
      <div className="results-heading">
        <div>
          <h2>Detection Results</h2>
          <p>{result.image}</p>
        </div>

        <div className="results-count">
          <CheckCircle size={18} />
          {result.detection_count} objects detected
        </div>
      </div>

      <img
        className="annotated-image"
        src={`${API_URL}${result.annotated_image_url}`}
        alt="Image with detected underwater waste"
      />

      <div className="download-section">
        <button
          className="download-button"
          onClick={handleDownload}
        >
          <Download size={18} />
          Download Annotated Image
        </button>

        {downloadError && (
          <p className="error-message">{downloadError}</p>
        )}
      </div>

      <h3>Detected Objects</h3>

      {result.detections.length === 0 ? (
        <p>No objects detected in this image.</p>
      ) : (
        <div className="detection-list">
          {result.detections.map((detection, index) => (
            <div className="detection-item" key={index}>
              <span>
                {detection.class_name.replaceAll("_", " ")}
              </span>
              <strong>
                {(detection.confidence * 100).toFixed(1)}%
              </strong>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

export default DetectionResults;