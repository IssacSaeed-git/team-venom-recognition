"""ResNet50 (ImageNet) transfer features for Flowers/Birds.

Lazy torch import: the dashboard must open and the classical route must work
even when torch/torchvision or the weights download are unavailable.
Weights (IMAGENET1K_V2, ~98MB) download automatically on first ResNet use,
so the first run needs internet. Features are cached on disk keyed by the
dataset file list, so retraining does not re-extract.

Birds also has an OPTIONAL fine-tuned variant (layer4+fc fine-tuned on the
150-species training split for 10 epochs, best checkpoint epoch 9;
test 80.28% vs 75.69% frozen).
Its 59MB slim weights (v2) are NOT bundled in the submission ZIP: they are
read from models/ next to the app, or downloaded once from WEIGHTS_URL /
$VENOM_FINETUNE_WEIGHTS_URL and cached there. If neither is available the
caller falls back to the frozen route — never a crash.
"""
import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

_MODEL = None
_TF = None
_FT_MODEL = None
_FT_META = None

# --- optional birds fine-tuned weights (hosted OUTSIDE the ZIP) ---
# GitHub Release asset URL (v1.0); override with the
# VENOM_FINETUNE_WEIGHTS_URL environment variable if needed.
WEIGHTS_URL = ("https://github.com/IssacSaeed-git/team-venom-recognition/"
               "releases/download/v1.0/birds_resnet50_finetune_best_slim_v2.pt")
FINETUNE_FILENAME = "birds_resnet50_finetune_best_slim_v2.pt"
# The same v2 file under the earlier canonical name is also accepted
# locally; both names must pass the v2 size + SHA-256 check below, so an
# older v1 weights file is never silently used.
FINETUNE_ALT_FILENAME = "birds_resnet50_finetune_best_slim.pt"
FINETUNE_SIZE = 61200093  # bytes (v2)
FINETUNE_SHA256 = "9434c3cfc37e2cad2d720a0c0dbc3bda980e9c020af5c85731863e2402234083"
# The fine-tuned head was trained on exactly these 150 species folders
# (sorted); the hash guards against applying it to a different class set.
FINETUNE_CLASSES_SHA256 = "4acc43768a58f05144aff3d6a1205f226ea67c9202b680e99c7b3d3ae354182f"
FINETUNE_N_CLASSES = 150


class ResNetUnavailable(RuntimeError):
    pass


def _load_model():
    global _MODEL, _TF
    if _MODEL is not None:
        return _MODEL, _TF
    try:
        import torch
        from torchvision.models import ResNet50_Weights, resnet50
    except Exception as exc:  # ImportError or broken install
        raise ResNetUnavailable(
            f"PyTorch is not available ({exc}). Install it (see README) "
            "or use the Classical feature source.") from exc
    try:
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)  # downloads ~98MB on first use
        model.fc = torch.nn.Identity()
        model.eval()
        _MODEL, _TF = model, weights.transforms()
    except Exception as exc:
        raise ResNetUnavailable(
            f"ResNet50 weights could not be loaded ({exc}). The first ResNet "
            "run needs internet to download ~98MB of weights; afterwards they "
            "are cached. You can use the Classical feature source meanwhile.") from exc
    return _MODEL, _TF


def _backbone_features(model, x):
    """Penultimate 2048-d features (works for frozen and fine-tuned models)."""
    import torch
    x = model.conv1(x); x = model.bn1(x); x = model.relu(x); x = model.maxpool(x)
    x = model.layer1(x); x = model.layer2(x); x = model.layer3(x); x = model.layer4(x)
    return torch.flatten(model.avgpool(x), 1)


def _extract(images, progress=None, label="ResNet50 features", variant="frozen",
             base_dir=None):
    """2048-d penultimate features for a list of PIL images (batched, CPU)."""
    if variant == "finetuned":
        model, tf, _ = _load_finetuned_model(base_dir, progress)
    else:
        model, tf = _load_model()  # raises ResNetUnavailable if torch is missing
    import torch
    rows, batch = [], 32
    with torch.inference_mode():
        for i in range(0, len(images), batch):
            chunk = images[i:i + batch]
            x = torch.stack([tf(im.convert("RGB")) for im in chunk])
            rows.append(_backbone_features(model, x).numpy().astype(np.float32))
            if progress:
                progress(min(1.0, (i + len(chunk)) / len(images)),
                         f"{label} {min(i + len(chunk), len(images))}/{len(images)}")
    return np.vstack(rows) if rows else np.empty((0, 2048), np.float32)


def _cache_key(dataset_key, paths):
    h = hashlib.sha256(dataset_key.encode())
    for p in paths:
        try:
            st = Path(p).stat()
            h.update(f"{p}|{st.st_size}|{int(st.st_mtime)}".encode())
        except OSError:
            h.update(str(p).encode())
    return h.hexdigest()[:16]


def extract_pair_cached(images, paths, dataset_key, base_dir, progress=None,
                        variant="frozen"):
    """(orig, flipped) ResNet features, disk-cached by file list + variant."""
    cache_dir = Path(base_dir) / ".feature_cache"
    tag = "resnet50" if variant == "frozen" else "resnet50_finetuned_v2"
    cache = cache_dir / f"{dataset_key}_{tag}_{_cache_key(dataset_key, paths)}.npz"
    if cache.exists():
        z = np.load(cache)
        if len(z["X"]) == len(images):
            if progress:
                progress(1.0, "ResNet50 features loaded from cache")
            return z["X"], z["X_flip"]
    def prog(frac, text, lo, hi):
        if progress:
            progress(lo + frac * (hi - lo), text)
    X = _extract(images, lambda f, t: prog(f, t, 0.0, 0.5), "ResNet50 features",
                 variant=variant, base_dir=base_dir)
    flipped = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in images]
    X_flip = _extract(flipped, lambda f, t: prog(f, t, 0.5, 1.0),
                      "ResNet50 flipped features", variant=variant,
                      base_dir=base_dir)
    try:
        cache_dir.mkdir(exist_ok=True)
        np.savez_compressed(cache, X=X, X_flip=X_flip)
    except OSError:
        pass  # cache is an optimisation, never a failure
    return X, X_flip


def feature_pair(image, variant="frozen", base_dir=None):
    """(orig, flipped) 2048-d features for one new photo (upload/camera)."""
    img = image.convert("RGB")
    X = _extract([img, img.transpose(Image.FLIP_LEFT_RIGHT)],
                 variant=variant, base_dir=base_dir)
    return X[0], X[1]


# ---------------- optional birds fine-tuned model ----------------

def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def finetune_classes_match(classes):
    """True only for the exact 150 species folders the head was trained on."""
    classes = sorted(classes)
    return (len(classes) == FINETUNE_N_CLASSES and
            hashlib.sha256("\n".join(classes).encode()).hexdigest()
            == FINETUNE_CLASSES_SHA256)


def resolve_finetune_weights(base_dir, progress=None):
    """Local models/ file first, then one-time download; else raise.

    Raises ResNetUnavailable with a clear message so the caller can fall
    back to the frozen route instead of crashing."""
    dest = Path(base_dir) / "models" / FINETUNE_FILENAME
    for cand in (dest, Path(base_dir) / "models" / FINETUNE_ALT_FILENAME):
        if (cand.exists() and cand.stat().st_size == FINETUNE_SIZE
                and _sha256(cand) == FINETUNE_SHA256):
            return cand
    url = os.environ.get("VENOM_FINETUNE_WEIGHTS_URL", "").strip() or WEIGHTS_URL
    if not url:
        raise ResNetUnavailable(
            "Fine-tuned birds weights are not available yet (optional 59MB "
            f"download). Place {FINETUNE_FILENAME} in the models/ folder or "
            "set VENOM_FINETUNE_WEIGHTS_URL — using the frozen ResNet50 "
            "route meanwhile.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    try:
        if progress:
            progress(0.0, "Downloading fine-tuned birds weights (~59MB)…")
        def hook(blocks, block_size, total):
            if progress and total > 0:
                progress(min(1.0, blocks * block_size / total),
                         "Downloading fine-tuned birds weights (~59MB)…")
        urllib.request.urlretrieve(url, tmp, reporthook=hook)
        if tmp.stat().st_size != FINETUNE_SIZE or _sha256(tmp) != FINETUNE_SHA256:
            tmp.unlink(missing_ok=True)
            raise ResNetUnavailable(
                "Downloaded fine-tuned weights failed the size/checksum "
                "check — using the frozen ResNet50 route meanwhile.")
        shutil.move(str(tmp), str(dest))
    except ResNetUnavailable:
        raise
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise ResNetUnavailable(
            f"Fine-tuned weights download failed ({exc}) — using the "
            "frozen ResNet50 route meanwhile.") from exc
    return dest


def _load_finetuned_model(base_dir, progress=None):
    """ResNet50 + fine-tuned layer4 and sqrt+L2 linear head, as trained."""
    global _FT_MODEL, _FT_META
    if _FT_MODEL is not None:
        return _FT_MODEL, _TF or _load_model()[1], _FT_META
    path = resolve_finetune_weights(base_dir, progress)
    try:
        import torch
        from torchvision.models import ResNet50_Weights, resnet50
    except Exception as exc:
        raise ResNetUnavailable(
            f"PyTorch is not available ({exc}). Install it (see README) "
            "or use the Classical feature source.") from exc
    try:
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)  # ~98MB ImageNet weights, cached

        class SqrtL2(torch.nn.Module):
            def forward(self, x):  # exact training-time prep
                x = torch.sqrt(torch.clamp(x, min=0) + 1e-6)
                return torch.nn.functional.normalize(x, p=2, dim=1)

        model.fc = torch.nn.Sequential(
            SqrtL2(), torch.nn.Linear(model.fc.in_features, FINETUNE_N_CLASSES))
        ck = torch.load(path, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(
            ck["trainable_state"], strict=False)
        if unexpected or any(k.startswith(("layer4.", "fc.")) for k in missing):
            raise RuntimeError("checkpoint does not match the model")
        model.eval()
        _FT_MODEL = model
        _FT_META = {"epoch": ck.get("epoch"), "best_val": ck.get("best_val")}
        if _TF is None:
            globals()["_TF"] = weights.transforms()
    except ResNetUnavailable:
        raise
    except Exception as exc:
        raise ResNetUnavailable(
            f"Fine-tuned birds model could not be loaded ({exc}) — using "
            "the frozen ResNet50 route meanwhile.") from exc
    return _FT_MODEL, _TF, _FT_META


def finetune_head_logits(X_orig, X_flip, base_dir):
    """Fine-tuned head decision scores, averaged over photo + mirror.

    Computed from fine-tuned backbone features through the trained
    sqrt+L2 -> Linear head, exactly as in the checkpoint."""
    model, _, meta = _load_finetuned_model(base_dir)
    import torch
    linear = model.fc[1]
    W = linear.weight.detach().numpy().astype(np.float64)
    b = linear.bias.detach().numpy().astype(np.float64)
    def prep(X):
        Z = np.sqrt(np.clip(np.asarray(X, np.float64), 0, None) + 1e-6)
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    logits = (prep(X_orig) @ W.T + prep(X_flip) @ W.T) / 2 + b
    return logits, meta


def finetune_head_topk(image, classes, base_dir, k=3):
    """Top-k (label, softmax confidence) from the fine-tuned head."""
    xo, xf = feature_pair(image, variant="finetuned", base_dir=base_dir)
    logits, _ = finetune_head_logits(xo[None], xf[None], base_dir)
    s = logits[0]
    e = np.exp(s - s.max()); probs = e / e.sum()
    order = np.argsort(probs)[::-1][:k]
    return [(classes[i], float(probs[i])) for i in order]
