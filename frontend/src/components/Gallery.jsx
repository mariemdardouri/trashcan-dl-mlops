import { useEffect, useState } from "react";
import { getImages } from "../imageService";
import { Search, ChevronLeft, ChevronRight, Image as ImageIcon } from "lucide-react";
import ImageCard from "./ImageCard";

const IMAGES_PER_PAGE = 24;

function Gallery({ selectedImage, onSelect }) {
  const [images, setImages] = useState([]);
  const [search, setSearch] = useState("");
  const [currentPage, setCurrentPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    async function fetchImages() {
      try {
        const data = await getImages();
        setImages(data);
      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
    }

    fetchImages();
  }, []);

  const filteredImages = images.filter((image) =>
    image.name.toLowerCase().includes(search.toLowerCase())
  );

  const totalPages = Math.ceil(filteredImages.length / IMAGES_PER_PAGE);

  const startIndex = (currentPage - 1) * IMAGES_PER_PAGE;

  const currentImages = filteredImages.slice(
    startIndex,
    startIndex + IMAGES_PER_PAGE
  );

  function handleSearch(event) {
    setSearch(event.target.value);
    setCurrentPage(1);
  }

  if (loading) {
    return <p className="loading-message">Loading image gallery...</p>;
  }

  if (error) {
    return <p className="error-message">{error}</p>;
  }

  return (
    <section className="gallery-section">
      <div className="section-heading">
        <div>
          <h2>Image Gallery</h2>
          <p>Select an underwater image to detect waste.</p>
        </div>

        <div className="image-count">
          <ImageIcon size={17} />
          {images.length} images
        </div>
      </div>

      <div className="gallery-search">
        <Search size={19} />
        <input
          type="text"
          placeholder="Search images by filename..."
          value={search}
          onChange={handleSearch}
        />
      </div>

      {currentImages.length === 0 ? (
        <p className="empty-message">No images found.</p>
      ) : (
        <div className="gallery-grid">
          {currentImages.map((image) => (
            <ImageCard
              key={image.name}
              image={image}
              isSelected={selectedImage?.name === image.name}
              onSelect={onSelect}
            />
          ))}
        </div>
      )}

      {totalPages > 1 && (
        <div className="pagination">
          <button
            disabled={currentPage === 1}
            onClick={() => setCurrentPage(currentPage - 1)}
          >
            <ChevronLeft size={18} />
            Previous
          </button>

          <span>
            Page {currentPage} of {totalPages}
          </span>

          <button
            disabled={currentPage === totalPages}
            onClick={() => setCurrentPage(currentPage + 1)}
          >
            Next
            <ChevronRight size={18} />
          </button>
        </div>
      )}
    </section>
  );
}

export default Gallery;
