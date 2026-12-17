"""Dataset registry, folder scanning/loading, and clearly-labelled DEMO data."""
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

VALID = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DATASETS = {
    "flowers": {
        "name": "🌸 Flowers Recognition", "short": "Flowers", "folder": "data/flowers",
        "classes": ["daisy", "dandelion", "rose", "sunflower", "tulip"],
        "source": "https://www.kaggle.com/datasets/alxmamaev/flowers-recognition",
        "source_name": "Kaggle — alxmamaev/flowers-recognition (4,242 images, 5 classes)",
        "layout": "data/flowers/daisy/*.jpg\n        data/flowers/dandelion/*.jpg\n        data/flowers/rose/*.jpg\n        data/flowers/sunflower/*.jpg\n        data/flowers/tulip/*.jpg",
        "note": "",
    },
    "tomato": {
        "name": "🍅 PlantVillage — Tomato Leaf Disease", "short": "PlantVillage Tomato",
        "folder": "data/tomato",
        "classes": ["bacterial_spot", "early_blight", "late_blight", "leaf_mold",
                    "septoria_leaf_spot", "spider_mites", "target_spot",
                    "yellow_leaf_curl", "mosaic_virus", "healthy"],
        "source": "https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset",
        "source_name": "Kaggle — abdallahalidev/plantvillage-dataset (tomato subset, 10 classes)",
        "layout": "data/tomato/bacterial_spot/*.jpg\n        data/tomato/early_blight/*.jpg\n        ... one folder per label (10 labels) ...\n        data/tomato/healthy/*.jpg",
        "note": "",
    },
    "birds": {
        "name": "🐦 Birds Recognition (CUB-200-2011)", "short": "Birds",
        "folder": "data/birds", "classes": None,  # folder-per-species, discovered at runtime
        "source": "https://www.kaggle.com/datasets/coolerextreme/cub-200-2011",
        "source_name": "Kaggle — coolerextreme/cub-200-2011 (200 species)",
        "layout": "data/birds/<species_name>/*.jpg   (one folder per species)",
        "note": ("A stratified 80/20 split over the species folders provided is used "
                 "for classification; cap images per species to keep training fast."),
    },
}


def scan_folder(root):
    """Return {class: [paths]} for folder-per-class layout (handles one nested level)."""
    root = Path(root)
    if not root.is_dir():
        return {}
    def classes_in(p):
        out = {}
        for d in sorted(x for x in p.iterdir() if x.is_dir()):
            files = sorted(f for f in d.rglob("*") if f.suffix.lower() in VALID)
            if files:
                out[d.name] = files
        return out
    found = classes_in(root)
    if len(found) <= 1:  # e.g. data/flowers/flowers/<class>
        for sub in sorted(x for x in root.iterdir() if x.is_dir()):
            nested = classes_in(sub)
            if len(nested) > len(found):
                found = nested
    return found


def load_images(root, max_per_class=None, progress=None):
    """Load images, skipping unreadable files and exact duplicates."""
    scanned = scan_folder(root)
    paths, labels, images, errors, seen = [], [], [], [], set()
    total = sum(min(len(v), max_per_class or len(v)) for v in scanned.values()) or 1
    done = 0
    for label, files in scanned.items():
        for path in files[:max_per_class]:
            done += 1
            if progress and done % 100 == 0:
                progress(done / total, f"Loading images {done}/{total}")
            try:
                with Image.open(path) as im:
                    im = im.convert("RGB")
                    thumb = im.copy(); thumb.thumbnail((512, 512))
                    digest = hashlib.md5(thumb.tobytes()).hexdigest()
                    if digest in seen:
                        errors.append((str(path), "duplicate image skipped")); continue
                    seen.add(digest)
                    images.append(im.copy()); labels.append(label); paths.append(str(path))
            except (OSError, UnidentifiedImageError) as exc:
                errors.append((str(path), str(exc)))
    return paths, np.asarray(labels), images, errors


def demo_data(dataset_key, per_class=60, dim=40, seed=42):
    """Synthetic feature blobs for UI preview ONLY. Never real results."""
    classes = DATASETS[dataset_key]["classes"] or [f"species_{i:02d}" for i in range(1, 13)]
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 2.0, size=(len(classes), dim))
    X, y = [], []
    for i, c in enumerate(classes):
        X.append(centres[i] + rng.normal(0, 2.3, size=(per_class, dim)))
        y.extend([c] * per_class)
    return np.vstack(X).astype(float), np.asarray(y), classes


def demo_feature_from_image(image, dim=40):
    """Map an uploaded photo into demo feature space (colour stats -> fixed projection)."""
    arr = np.asarray(image.convert("RGB").resize((64, 64)), dtype=float) / 255.0
    stats = np.concatenate([arr.mean(axis=(0, 1)), arr.std(axis=(0, 1)),
                            np.histogram(arr[..., 0], bins=16, range=(0, 1), density=True)[0],
                            np.histogram(arr[..., 1], bins=16, range=(0, 1), density=True)[0],
                            np.histogram(arr[..., 2], bins=16, range=(0, 1), density=True)[0]])
    rng = np.random.default_rng(7)
    proj = rng.normal(0, 1.0, size=(len(stats), dim))
    return (stats @ proj) * 2.0


def class_counts(labels):
    return dict(sorted(Counter(labels).items()))
# Bonus features 1 & 2 - Cause and treatment/prevention card
# (general agricultural information for study only)
DISEASE_INFO = {
    "bacterial_spot": {
        "symptoms": "Small angular brown spots on the leaves; heavily infected leaves may drop.",
        "cause": "Bacterium Xanthomonas — spreads when water is splashed on the leaves and in high humidity.",
        "treatment": "Remove infected leaves immediately and dispose of them away from the plants. Avoid touching healthy plants after handling infected ones.",
        "prevention": "Water at the roots (do not spray the leaves), good ventilation, healthy seeds and seedlings, and preventive copper fungicide following the agriculture ministry's guidance."},
    "early_blight": {
        "symptoms": "Circular brown spots with concentric rings on the lower leaves, with yellowing around them.",
        "cause": "Fungus Alternaria solani — lives in soil and plant debris and becomes active with humidity and heat.",
        "treatment": "Remove the infected lower leaves and mulch the soil to stop the fungus splashing up from the soil.",
        "prevention": "Regular watering from below, spacing between plants, crop rotation, and preventive fungicide at the first sign."},
    "late_blight": {
        "symptoms": "Dark water-soaked spots on leaves and stems that spread quickly, with a white coating under the leaf in humid conditions. The most dangerous tomato disease.",
        "cause": "Fungus Phytophthora infestans — spreads quickly in high humidity and moderate temperatures.",
        "treatment": "Remove infected parts immediately and burn or bury them far away — the disease spreads quickly in humidity.",
        "prevention": "Strong ventilation, avoid watering in the evening, grow resistant varieties, and preventive fungicide in the humid season."},
    "leaf_mold": {
        "symptoms": "Yellow spots on the upper leaf surface, with a grey/green velvety coating underneath.",
        "cause": "Fungus Passalora fulva — high humidity and poor ventilation, especially in greenhouses.",
        "treatment": "Remove infected leaves and reduce greenhouse humidity immediately.",
        "prevention": "Good ventilation, morning watering at the roots, spacing between plants, and avoid overcrowding."},
    "septoria_leaf_spot": {
        "symptoms": "Small circular spots with black dots in the centre on the lower leaves, growing larger over time.",
        "cause": "Fungus Septoria lycopersici — from soil and plant debris, spread by water splashed on the leaves.",
        "treatment": "Remove infected leaves and mulch around the plant to stop the fungus reaching it from the soil.",
        "prevention": "Water from below, ventilation, crop rotation, and clearing plant debris at the end of the season."},
    "spider_mites": {
        "symptoms": "Small yellow dots and mottling on the leaf, fine spider webs underneath, and the leaf may dry out.",
        "cause": "Red spider mite (insect) — active in hot, dry weather.",
        "treatment": "Spray the leaves with a strong jet of water from below (especially the underside), and remove severely infected leaves.",
        "prevention": "Moderate humidity (dryness makes it worse), regular inspection of leaf undersides, and neem oil or natural enemies following agricultural guidance."},
    "target_spot": {
        "symptoms": "Brown spots with target-like rings on leaves and stems, similar to early blight.",
        "cause": "Fungus Corynespora cassiicola — high humidity and heat, carried by water and air.",
        "treatment": "Remove infected leaves and improve ventilation around the plant.",
        "prevention": "Water at the roots, spacing between plants, crop rotation, and preventive fungicide when needed."},
    "yellow_leaf_curl": {
        "symptoms": "Leaves turn yellow, curl and stunt, and plant growth stops. A viral disease carried by whiteflies.",
        "cause": "TYLCV virus — carried by whiteflies from an infected plant to a healthy one.",
        "treatment": "Remove the infected plant immediately (the virus has no cure) and control whiteflies.",
        "prevention": "Insect-proof netting, resistant varieties, and planting away from infected plants."},
    "mosaic_virus": {
        "symptoms": "Light and dark green mosaic pattern on the leaf, distortion and weak growth. No cure.",
        "cause": "Tomato mosaic virus (ToMV) — transmitted by touch, contaminated tools and infected seeds.",
        "treatment": "Remove the infected plant immediately and wash hands and tools after handling it.",
        "prevention": "Healthy seeds, disinfecting tools, and controlling aphids (the insect vector)."},
    "healthy": {
        "symptoms": "The leaf is smooth and green, with no spots, yellowing or curling.",
        "cause": "No cause — the leaf is healthy.",
        "treatment": "No disease — just keep up regular checks.",
        "prevention": "Regular watering at the roots, good ventilation, weekly inspection of leaf undersides, and balanced fertilization."},
}
