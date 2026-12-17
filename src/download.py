"""One-click Kaggle download + organise into data/<dataset>/<class>/.

Uses kagglehub (anonymous download works for these public datasets; if
Kaggle ever asks for credentials, kagglehub prompts for them). The raw
archive stays in the kagglehub cache; only the needed subset is copied
into the project data folder, in exactly the layout the dashboard and
the reported results use:

- flowers: all images, 5 class folders.
- tomato:  colour images only, first 400 filenames per class (10 classes).
- birds:   first 150 species folders (the species the fine-tuned head
           was trained on).
"""
import shutil
from pathlib import Path

VALID = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

HANDLES = {
    "flowers": "alxmamaev/flowers-recognition",
    "tomato": "abdallahalidev/plantvillage-dataset",
    "birds": "coolerextreme/cub-200-2011",
}

FLOWER_CLASSES = ["daisy", "dandelion", "rose", "sunflower", "tulip"]

TOMATO_MAP = {
    "Tomato___Bacterial_spot": "bacterial_spot",
    "Tomato___Early_blight": "early_blight",
    "Tomato___Late_blight": "late_blight",
    "Tomato___Leaf_Mold": "leaf_mold",
    "Tomato___Septoria_leaf_spot": "septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "spider_mites",
    "Tomato___Target_Spot": "target_spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "yellow_leaf_curl",
    "Tomato___Tomato_mosaic_virus": "mosaic_virus",
    "Tomato___healthy": "healthy",
}


def _images(folder):
    return sorted(f for f in Path(folder).rglob("*")
                  if f.is_file() and f.suffix.lower() in VALID)


def _copy(files, dest):
    dest.mkdir(parents=True, exist_ok=True)
    copied = 0
    for f in files:
        target = dest / f.name
        if not target.exists():
            shutil.copy2(f, target)
            copied += 1
    return copied


def _find_dir(root, names):
    """First directory under root whose name is in names (case-insensitive)."""
    wanted = {n.lower() for n in names}
    for p in sorted(Path(root).rglob("*")):
        if p.is_dir() and p.name.lower() in wanted:
            return p
    return None


def organise(ds_key, source_root, dest_root):
    """Copy the needed subset from an extracted Kaggle archive.

    Returns (classes, images) counts now present under dest_root.
    """
    source_root, dest_root = Path(source_root), Path(dest_root)
    if ds_key == "flowers":
        for cls in FLOWER_CLASSES:
            src = _find_dir(source_root, [cls])
            if src is not None:
                _copy(_images(src), dest_root / cls)
    elif ds_key == "tomato":
        colour = _find_dir(source_root, ["color"]) or source_root
        for raw_name, label in TOMATO_MAP.items():
            src = _find_dir(colour, [raw_name])
            if src is not None:
                _copy(_images(src)[:400], dest_root / label)
    elif ds_key == "birds":
        # Species folders look like 001.Black_footed_Albatross; keep the
        # first 150 so the fine-tuned head's class list matches.
        species = sorted(
            (p for p in source_root.rglob("*")
             if p.is_dir() and p.name[:3].isdigit() and "." in p.name),
            key=lambda p: p.name)
        seen = {}
        for p in species:
            seen.setdefault(p.name, p)
        for name in sorted(seen)[:150]:
            _copy(_images(seen[name]), dest_root / name)
    else:
        raise ValueError(f"Unknown dataset: {ds_key}")

    classes = [d for d in sorted(dest_root.iterdir()) if d.is_dir()] \
        if dest_root.is_dir() else []
    total = sum(len(_images(d)) for d in classes)
    return len(classes), total


def download_from_kaggle(ds_key, dest_root):
    """Download the dataset from Kaggle and organise it. Returns counts."""
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "kagglehub is not installed — run: pip install kagglehub") from exc
    source = kagglehub.dataset_download(HANDLES[ds_key])
    classes, total = organise(ds_key, source, dest_root)
    if total == 0:
        raise RuntimeError(
            "Download finished but no images were recognised in the "
            "archive layout — download manually from the Kaggle page "
            "instead (link in the README).")
    return classes, total
