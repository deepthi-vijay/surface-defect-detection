import cv2
import numpy as np
from skimage.feature import hog, graycomatrix, graycoprops

def to_rgb(image):
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.shape[2] == 4 else image

def to_gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

def enhance_image(gray, method="CLAHE"):
    if method == "CLAHE":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)
    if method == "Histogram Equalization":
        return cv2.equalizeHist(gray)
    return gray.copy()

def apply_filter(gray, method, k=5):
    if method == "Gaussian":
        return cv2.GaussianBlur(gray, (k, k), 0)
    if method == "Median":
        return cv2.medianBlur(gray, k)
    if method == "Mean":
        return cv2.blur(gray, (k, k))
    if method == "Bilateral":
        return cv2.bilateralFilter(gray, 9, 75, 75)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(gray, -1, kernel)

def fft_spectrum(gray):
    f = np.fft.fft2(gray)
    shifted = np.fft.fftshift(f)
    magnitude = 20 * np.log(np.abs(shifted) + 1)
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    return magnitude.astype(np.uint8)

def frequency_filter(gray, radius=25, mode="Low-pass"):
    rows, cols = gray.shape
    crow, ccol = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    mask = ((x - ccol) ** 2 + (y - crow) ** 2) <= radius ** 2
    if mode == "High-pass":
        mask = ~mask
    f = np.fft.fftshift(np.fft.fft2(gray))
    filtered = f * mask
    result = np.abs(np.fft.ifft2(np.fft.ifftshift(filtered)))
    return cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

def segment_image(gray, method="Otsu", threshold=127):
    if method == "Otsu":
        _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "Adaptive":
        block = min(31, max(3, (min(gray.shape) // 2) * 2 - 1))
        out = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 2)
    else:
        _, out = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    return out

def morphology(mask, method="Opening"):
    kernel = np.ones((3, 3), np.uint8)
    operations = {
        "Opening": cv2.MORPH_OPEN,
        "Closing": cv2.MORPH_CLOSE,
        "Erosion": None,
        "Dilation": None,
    }
    if method == "Erosion":
        return cv2.erode(mask, kernel, iterations=1)
    if method == "Dilation":
        return cv2.dilate(mask, kernel, iterations=1)
    return cv2.morphologyEx(mask, operations[method], kernel)

def extract_features(rgb):
    # Fixed-size input makes the feature vector consistent across images.
    image = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    feats = {}
    feats["intensity_mean"] = float(np.mean(gray))
    feats["intensity_std"] = float(np.std(gray))
    feats["intensity_min"] = float(np.min(gray))
    feats["intensity_max"] = float(np.max(gray))
    feats["intensity_median"] = float(np.median(gray))
    feats["intensity_entropy"] = float(-np.sum((p := np.histogram(gray, bins=256, range=(0,256), density=True)[0])[p > 0] * np.log2(p[p > 0] + 1e-12)))

    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-9)
    for i, value in enumerate(hist):
        feats[f"colour_hist_{i}"] = float(value)

    glcm_img = (gray // 16).astype(np.uint8)
    glcm = graycomatrix(glcm_img, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                        levels=16, symmetric=True, normed=True)
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]:
        vals = graycoprops(glcm, prop)[0]
        for i, value in enumerate(vals):
            feats[f"glcm_{prop}_{i}"] = float(value)

    hog_vec = hog(gray, orientations=9, pixels_per_cell=(16, 16),
                  cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)
    for i, value in enumerate(hog_vec):
        feats[f"hog_{i}"] = float(value)

    # Simple shape descriptors from Otsu foreground regions.
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        x, y, w, h = cv2.boundingRect(cnt)
        feats["shape_area_ratio"] = float(area / (128 * 128))
        feats["shape_perimeter"] = float(perimeter)
        feats["shape_aspect_ratio"] = float(w / max(h, 1))
        feats["shape_extent"] = float(area / max(w * h, 1))
    else:
        feats.update({"shape_area_ratio": 0.0, "shape_perimeter": 0.0,
                      "shape_aspect_ratio": 0.0, "shape_extent": 0.0})
    return feats
