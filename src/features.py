"""Per-dataset hand-crafted feature extraction, per dataset.

- Flowers: HOG (8x8 cells) + HSV histogram (3x32) on 128x128.
- Tomato: HSV histogram (96) + LBP texture (46) = 142, BlockPCA prep.
- Birds: HSV 8x8x8 histogram (whole + centre crop, Hellinger) + HOG + LBP grid.
Extraction is deterministic per image and learns nothing from the dataset,
so it cannot leak; all fitted transforms live inside sklearn Pipelines.
"""
import numpy as np
from PIL import Image
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern
from skimage.transform import resize


def _rgb128(image):
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"))
    else:
        arr = np.asarray(image)
    return resize(arr, (128, 128), anti_aliasing=True, preserve_range=True).astype("uint8")


def flowers_features(image):
    arr = _rgb128(image)
    hsv = rgb2hsv(arr)
    hist = []
    for c in range(3):
        h, _ = np.histogram(hsv[:, :, c], bins=32, range=(0, 1), density=True)
        hist.extend(h)
    gray = np.dot(arr[..., :3], [0.299, 0.587, 0.114]) / 255.0
    shape = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                cells_per_block=(2, 2), block_norm="L2-Hys")
    return np.concatenate([shape, hist]).astype(np.float32)


class BlockPCA(BaseEstimator, TransformerMixin):
    """Tomato prep: StandardScaler -> weight LBP block x0.75 -> PCA (fit on train only)."""

    def __init__(self, n_hsv=96, weight=0.75, n_components=80):
        self.n_hsv, self.weight, self.n_components = n_hsv, weight, n_components

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.scaler_ = StandardScaler().fit(X)
        n = max(2, min(self.n_components, X.shape[0] - 1, X.shape[1]))
        self.pca_ = PCA(n_components=n, random_state=42).fit(self._w(self.scaler_.transform(X)))
        self.n_features_in_ = X.shape[1]
        return self

    def _w(self, Z):
        Z = Z.copy(); Z[:, self.n_hsv:] *= self.weight; return Z

    def transform(self, X):
        return self.pca_.transform(self._w(self.scaler_.transform(np.asarray(X, float))))


def _lbp_hist(m, bins):
    h, _ = np.histogram(m.ravel(), bins=bins, range=(0, bins), density=True)
    return h


def tomato_features(image):
    orig = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image).astype("uint8"))
    img = orig.resize((128, 128))
    hsv_arr = np.array(orig.convert("HSV").resize((128, 128)))
    hsv_for_lbp = np.array(img.convert("HSV"))
    hsv = []
    for c in range(3):
        h, _ = np.histogram(hsv_arr[:, :, c], bins=32, range=(0, 255), density=True)
        hsv.extend(h)
    gray = rgb2gray(np.array(img) / 255.0)
    hsv_f = hsv_for_lbp / 255.0
    lbp = np.concatenate([
        _lbp_hist(local_binary_pattern(gray, P=8, R=1, method="uniform"), 10),
        _lbp_hist(local_binary_pattern(hsv_f[:, :, 1], P=16, R=2, method="uniform"), 18),
        _lbp_hist(local_binary_pattern(hsv_f[:, :, 2], P=16, R=2, method="uniform"), 18)])
    return np.concatenate([hsv, lbp]).astype(float)


def yellow_brown_share(image):
    """Severity hint: share of leaf pixels in the yellow/brown hue range."""
    img = (image.convert("RGB") if isinstance(image, Image.Image)
           else Image.fromarray(np.asarray(image).astype("uint8")))
    hsv = np.array(img.convert("HSV").resize((128, 128)))
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    leaf = (sat > 40) & (val > 40)
    return float((leaf & (hue >= 14) & (hue <= 45)).sum() / leaf.sum()) if leaf.sum() else 0.0


def _hist_hsv_888(arr):
    hsv = np.array(Image.fromarray(arr).convert("HSV"), dtype=float)
    h, _ = np.histogramdd(hsv.reshape(-1, 3), bins=(8, 8, 8),
                          range=((0, 256), (0, 256), (0, 256)))
    h = h.ravel(); h = h / (h.sum() + 1e-8)
    return np.sqrt(h)  # Hellinger


def birds_features(image):
    arr = _rgb128(image)
    centre = arr[32:96, 32:96]
    gray = rgb2gray(arr / 255.0)
    shape = hog(gray, orientations=9, pixels_per_cell=(16, 16),
                cells_per_block=(2, 2), block_norm="L2-Hys")
    codes = local_binary_pattern(gray, 8, 1, "uniform")
    lbp = []
    for i in range(2):
        for j in range(2):
            cell = codes[i * 64:(i + 1) * 64, j * 64:(j + 1) * 64]
            hist = np.bincount(cell.astype(int).ravel(), minlength=10)[:10].astype(float)
            lbp.append(np.sqrt(hist / (hist.sum() + 1e-8)))
    return np.concatenate([_hist_hsv_888(arr), _hist_hsv_888(centre), shape,
                           np.concatenate(lbp)]).astype(np.float32)


class SqrtL2(BaseEstimator, TransformerMixin):
    """ResNet-route prep: sqrt -> L2 normalise. No scaler/PCA — PCA on ResNet
    features destroyed accuracy in testing (birds 60.06% with PCA vs 75.69%
    without). Learns nothing, so it cannot leak."""

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        Z = np.sqrt(np.clip(np.asarray(X, float), 0, None))
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)


EXTRACTORS = {"flowers": flowers_features, "tomato": tomato_features, "birds": birds_features}
FEATURE_NOTES = {
    "flowers": "HOG (8×8 cells) + HSV histogram",
    "tomato": "HSV histogram (96) + LBP texture (46) = 142, BlockPCA(80)",
    "birds": "HSV 8×8×8 (whole + centre) + HOG + LBP grid fusion",
}


def extract_batch(images, dataset_key, progress=None):
    fn = EXTRACTORS[dataset_key]
    rows = []
    for i, im in enumerate(images):
        rows.append(fn(im))
        if progress and (i % 100 == 0 or i == len(images) - 1):
            progress((i + 1) / len(images), f"Extracting features {i + 1}/{len(images)}")
    return np.vstack(rows)
