
import { useState, useRef, useEffect } from "react";
import { getImages } from "./imageService";
import {
  ScanSearch,
  LoaderCircle,
  Waves,
  Upload,
  Images,
  X,
  RotateCcw,
} from "lucide-react";

import Header from "./components/Header";
import Gallery from "./components/Gallery";
import DetectionResults from "./components/DetectionResults";
import "./App.css";

const API_URL = "";

function App() {
  const [selectedImage, setSelectedImage] = useState(null);
  const [uploadedFile, setUploadedFile] = useState(null);
  const [uploadedPreview, setUploadedPreview] = useState(null);

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [isGalleryOpen, setIsGalleryOpen] = useState(false);

  const fileInputRef = useRef(null);

  // Preload dataset images when the application starts.
  useEffect(() => {
    getImages().catch((error) => {
      console.error("Image preloading failed:", error);
    });
  }, []);

  // Clean up the local image preview when it changes or the component unmounts.
  useEffect(() => {
    return () => {
      if (uploadedPreview) {
        setTimeout(() => URL.revokeObjectURL(uploadedPreview), 1000);
      }
    };
  }, [uploadedPreview]);

  // Select an image from the computer.
  function handleFileChange(event) {
    const file = event.target.files?.[0];

    if (!file) return;

    const allowedTypes = ["image/jpeg", "image/png"];

    if (!allowedTypes.includes(file.type)) {
      setError("Please select a JPG, JPEG or PNG image.");
      event.target.value = "";
      return;
    }

    setSelectedImage(null);
    setUploadedFile(file);
    setUploadedPreview(URL.createObjectURL(file));

    setResult(null);
    setError("");

    // Allow selecting the same file again later.
    event.target.value = "";
  }

  // Select an image from the dataset gallery.
  function handleImageSelect(image) {
    setSelectedImage(image);
    setUploadedFile(null);
    setUploadedPreview(null);

    setResult(null);
    setError("");
  }

  // Select an image from the gallery and close the popup.
  function handleGallerySelect(image) {
    handleImageSelect(image);
    setIsGalleryOpen(false);
  }

  // Run the detection using the selected image.
  async function handleDetection() {
    if (!selectedImage && !uploadedFile) return;

    setLoading(true);
    setError("");
    setResult(null);

    try {
      let response;

      if (uploadedFile) {
        // Detection for an image uploaded from the computer.
        const formData = new FormData();
        formData.append("file", uploadedFile);

        response = await fetch(`${API_URL}/api/detect-upload`, {
          method: "POST",
          body: formData,
        });
      } else {
        // Detection for an image selected from the dataset.
        response = await fetch(
          `${API_URL}/api/detect/${encodeURIComponent(selectedImage.name)}`,
          { method: "POST" }
        );
      }

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Detection failed.");
      }

      setResult(data);
    } catch (err) {
      setError(err.message || "An unexpected error occurred.");
    } finally {
      setLoading(false);
    }
  }

  const hasSelectedImage = Boolean(selectedImage || uploadedFile);

  const selectedImageName = uploadedFile
    ? uploadedFile.name
    : selectedImage?.name;

  function handleReset() {
    setSelectedImage(null);
    setUploadedFile(null);
    setUploadedPreview(null);
    setResult(null);
    setError("");
    setIsGalleryOpen(false);

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  return (
    <div className="app">
      <Header />

      <main className="main-content">
        {/* Welcome section */}
        <section className="welcome-section">
          <div className="welcome-icon">
            <Waves size={28} />
          </div>

          <div>
            <h2>Discover underwater waste with AI</h2>
            <p>
              Select an image from the TrashCan dataset or upload your own
              image to detect underwater waste automatically.
            </p>
          </div>
        </section>

        {/* Image selection buttons */}
        <section className="image-selection-section">
          <div className="section-heading">
            <div>
              <h2>Choose an Image</h2>
              <p>Select an image source to start detection.</p>
            </div>
          </div>

          <div className="image-source-buttons">
            <button
              className="source-button"
              onClick={() => setIsGalleryOpen(true)}
              disabled={loading}
            >
              <Images size={19} />
              Dataset Gallery
            </button>

            <button
              className="source-button"
              onClick={() => fileInputRef.current?.click()}
              disabled={loading}
            >
              <Upload size={19} />
              Upload Image
            </button>

            <input
              ref={fileInputRef}
              type="file"
              accept=".jpg,.jpeg,.png,image/jpeg,image/png"
              onChange={handleFileChange}
              hidden
            />
          </div>

          {/* Selected image preview */}
          {(uploadedFile || selectedImage) && (
            <div className="uploaded-preview">
              <h3>
                {uploadedFile ? "Uploaded Image" : "Selected Dataset Image"}
              </h3>

              <img
                src={
                  uploadedFile
                    ? uploadedPreview
                    : `${API_URL}${selectedImage.url}`
                }
                alt="Selected underwater image preview"
              />

              <p>
                {uploadedFile ? uploadedFile.name : selectedImage.name}
              </p>
            </div>
          )}
        </section>

        {/* Selected image and detection button */}
        <section className="detection-panel">
          <div className="selected-image-info">
            <h3>Selected Image</h3>

            {hasSelectedImage ? (
              <p>{selectedImageName}</p>
            ) : (
              <p>No image selected</p>
            )}
          </div>

          <div className="detection-actions">
            <button
              className="detect-button"
              onClick={handleDetection}
              disabled={!hasSelectedImage || loading}
            >
              {loading ? (
                <>
                  <LoaderCircle className="spinner" size={19} />
                  Analyzing...
                </>
              ) : (
                <>
                  <ScanSearch size={19} />
                  Detect Underwater Waste
                </>
              )}
            </button>

            <button
              className="reset-button"
              onClick={handleReset}
              disabled={loading || (!hasSelectedImage && !result && !error)}
            >
              <RotateCcw size={18} />
              Reset
            </button>
          </div>
        </section>

        {/* Error message */}
        {error && <div className="error-message">{error}</div>}

        {/* Detection results */}
        <DetectionResults result={result} />
      </main>

      {/* Dataset gallery popup */}
      {isGalleryOpen && (
        <div
          className="gallery-modal-overlay"
          onClick={() => setIsGalleryOpen(false)}
        >
          <div
            className="gallery-modal"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="gallery-modal-header">
              <div>
                <h2>Dataset Gallery</h2>
                <p>Select an image from the TrashCan dataset.</p>
              </div>

              <button
                className="gallery-close-button"
                onClick={() => setIsGalleryOpen(false)}
                aria-label="Close gallery"
              >
                <X size={22} />
              </button>
            </div>

            <Gallery
              selectedImage={selectedImage}
              onSelect={handleGallerySelect}
            />
          </div>
        </div>
      )}

      {/* Footer */}
      <footer className="app-footer">
        <p>TrashCan AI · Underwater Waste Detection System</p>
      </footer>
    </div>
  );
}

export default App;
