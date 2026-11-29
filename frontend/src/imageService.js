
const API_URL = "";

let imagesCache = null;
let imagesPromise = null;

export function getImages() {
  if (imagesCache !== null) {
    return Promise.resolve(imagesCache);
  }

  if (imagesPromise !== null) {
    return imagesPromise;
  }

  imagesPromise = fetch(`${API_URL}/api/images`)
    .then((response) => {
      if (!response.ok) {
        throw new Error("Could not load images.");
      }

      return response.json();
    })
    .then((data) => {
      imagesCache = data.images;
      return imagesCache;
    })
    .catch((error) => {
      imagesPromise = null;
      throw error;
    });

  return imagesPromise;
}
