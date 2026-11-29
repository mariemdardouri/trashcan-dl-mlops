
function ImageCard({ image, isSelected, onSelect }) {
  const API_URL = "";

  return (
    <div
      className={`image-card ${isSelected ? "selected" : ""}`}
      onClick={() => onSelect(image)}
    >
      <img
        src={`${API_URL}${image.url}`}
        alt={image.name}
        loading="lazy"
      />

      <div className="image-card-info">
        <span>{image.name}</span>
        {isSelected && <span className="selected-label">Selected</span>}
      </div>
    </div>
  );
}

export default ImageCard;
