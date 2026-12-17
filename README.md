# 👑 Team Venom — Recognition Dashboard

One Streamlit dashboard for three image-recognition datasets — **Flowers**,
**PlantVillage Tomato**, and **Birds (CUB-200-2011)**. Choose the dataset
first, then the algorithm (**KNN / SVM / K-Means / Compare All**), train,
compare, and predict new images by **upload or camera photo**, side by side.

## Run it (start here)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).
**Test this on your own laptop before the presentation** and keep a
screenshot of the dashboard as backup.

On a Windows laptop without a GPU, install the CPU build of PyTorch first
(smaller download), then the rest:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
streamlit run app.py
```

**Choosing a dataset/algorithm alone shows no results.** Pick dataset →
algorithm → data source → feature source in the sidebar, then press
**▶ Train & Compare**; metrics, charts, image upload and camera appear
after training. The upload and camera boxes are visible (locked) before
training so you can see where they unlock.

No dataset yet? Switch **Data source → DEMO (synthetic preview)** in the
sidebar, then press **▶ Train & Compare** to see the full interface.
⚠️ DEMO numbers are synthetic — **never** use them in the report or
screenshots.

### First ResNet run — read this before presentation day

Flowers and Birds default to **ResNet50 transfer features**. The first
time you train with them, the app downloads the ResNet50 weights
(~98MB, internet needed once) and extracts features for every image
(original + mirrored), which can take roughly **15–30 minutes for
Flowers and 30–60 minutes for Birds** on a CPU laptop. Features are
cached on disk (`.feature_cache/`), so later runs start fast, and
predicting one new photo takes about half a second. Do this first run
at home, not in the presentation room.

If PyTorch or the weights download are unavailable, the dashboard still
opens: training automatically falls back to the **Classical** feature
source with a warning, and you can also select Classical manually.
Classical results are much lower on Flowers/Birds (see table), so it is
a safety net, not the main route.

## Datasets (not included in the ZIP — one-click Kaggle download)

When the selected dataset folder is empty, the sidebar shows a
**⬇️ Download dataset from Kaggle** button. It downloads the dataset
from Kaggle (flowers ~225MB, tomato ~2GB, birds ~2.8GB; internet
needed once) and organises it into the folder automatically — tomato
keeps the colour images, first 400 per class; birds keeps the first
150 species. Manual download from the links below also works.

| Dataset | Source | Put images in |
|---|---|---|
| Flowers (5 classes) | https://www.kaggle.com/datasets/alxmamaev/flowers-recognition | `data/flowers/<class>/*.jpg` — daisy, dandelion, rose, sunflower, tulip |
| PlantVillage Tomato (10 classes) | https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset | `data/tomato/<label>/*.jpg` — bacterial_spot, early_blight, late_blight, leaf_mold, septoria_leaf_spot, spider_mites, target_spot, yellow_leaf_curl, mosaic_virus, healthy |
| Birds CUB-200-2011 | https://www.kaggle.com/datasets/coolerextreme/cub-200-2011 | `data/birds/<species_name>/*.jpg` — one folder per species |

The sidebar folder path is configurable, and a per-class cap keeps
training fast (especially for Birds).

## Method

- Stratified **80/20 train/test split, `random_state=42`, BEFORE** any
  fitted transform — no data leakage.
- **5-fold cross-validation** on the training set; the automatic model
  recommendation uses CV, so the test set stays an honest final check.
- Metrics: **Accuracy, Precision, Recall, F1 (macro)**, confusion
  matrix, classification report.
- **K-Means**: elbow curve, silhouette, ARI, NMI, PCA-2D plot with
  centroids, crosstab vs true class.
- Optional **GridSearchCV** tuning (sidebar toggle).
- Features, per dataset:
  - **Flowers / Birds (default): ResNet50 transfer learning** — frozen
    ImageNet-pretrained ResNet50 as a feature extractor (2048-d),
    sqrt + L2 normalisation (no PCA: PCA on these features destroyed
    accuracy in our tests), with horizontal-flip augmentation /
    test-time augmentation. KNN, SVM and K-Means run on top of these
    features, so the required algorithms are unchanged.
  - **Flowers / Birds (fallback): classical features** — HOG + HSV
    histogram (Flowers); HSV + HOG + LBP fusion (Birds), with
    StandardScaler → PCA inside an sklearn Pipeline, fit on train only.
  - **Tomato: classical features** — HSV histogram (96) + LBP texture
    (46) = 142, BlockPCA scaler → PCA(80) inside the Pipeline;
    SVM default C=10.

## Real results (measured, same split for every route)

Stratified 80/20 split, `random_state=42`; tuning/CV on train only;
test set evaluated once per route. Birds = first 150 species
(8,821 images), Flowers = 4,311 images, Tomato = 3,971 images
(max 400/class).

| Dataset | Route | Best model | Test accuracy | 5-fold CV |
|---|---|---|---|---|
| Flowers | ResNet50 transfer | SVM | **93.97%** | 93.36% ± 0.73 |
| Flowers | Classical | SVM | 55.04% | 49.88% |
| Tomato | Classical (HSV+LBP) | SVM C=10 | **95.60%** | 94.02% |
| Tomato | Classical, SVM C=1 | SVM | 92.96% | 91.81% |
| Birds (150 species) | ResNet50 transfer | LinearSVM + flip TTA | **75.69%** | 76.54% ± 0.67 |
| Birds (150 species) | ResNet50 fine-tuned (optional bonus head) | fine-tuned linear head + flip TTA | **80.28%** | 82.08% validation* |
| Birds (150 species) | Classical | SVM | 12.24% | 12.10% |

\* The fine-tuned head was selected by a validation carve-out from the
training split (not 5-fold CV), then evaluated once on the test set.
It is shown in the app separately from the KNN/SVM comparison — it is
not an SVM/KNN result. When the fine-tuned route is selected, the
KNN/SVM/K-Means comparison still runs, on the fine-tuned backbone
features.

Hand-crafted features work well on tomato leaves (one leaf, plain
background) but have a low ceiling on natural flower photos and on
150 similar bird species — that gap is exactly why transfer learning
was added, and comparing the two routes is part of the project.

## Optional: fine-tuned Birds model (+accuracy)

Birds has an extra sidebar feature source, **ResNet50 fine-tuned
(optional, birds)**: ResNet50 layer4 + a sqrt+L2 linear head were
fine-tuned for **10 epochs** (best checkpoint: epoch 9) on the 150-species training split
(validation carve-out for checkpoint selection, flip augmentation/TTA,
whole image — no bounding boxes). Measured on the same test split:
**80.28%** vs **75.69%** for the frozen route.

The fine-tuned weights are a **59MB** file and are deliberately **not
inside the submission ZIP** (10MB limit). The app resolves them in
this order:

1. `models/birds_resnet50_finetune_best_slim_v2.pt` next to `app.py`
   (place the file there manually; the same v2 file renamed to
   `birds_resnet50_finetune_best_slim.pt` is also accepted — either
   way it must pass the size + SHA-256 check, so the older v1
   weights file will not be used), or
2. a one-time download from the GitHub Release
   (https://github.com/IssacSaeed-git/team-venom-recognition/releases/tag/v1.0),
   cached into `models/` after a size + SHA-256 check. The
   `VENOM_FINETUNE_WEIGHTS_URL` environment variable can override the
   download URL if needed.
3. If the weights are unavailable or the download fails, the app
   shows a warning and **falls back to the frozen ResNet50 route**
   automatically — it never crashes. The head also only activates for
   the exact 150 species folders it was trained on.

First fine-tuned run also extracts features for every image (cached
separately from the frozen features), like the frozen route.

## Requirements implemented

Suitable available datasets · cleaning (unreadable/duplicate audit) ·
feature extraction · normalization/standardization · KNN classification ·
K-Means clustering · SVM + GaussianNB + Logistic Regression ·
performance comparison · Accuracy/Precision/Recall/F1/Confusion
Matrix/Cross-validation · interactive Streamlit dashboard · new-image
upload/camera input with classification + cluster result ·
functions/modules · correct split without leakage.

## Bonus features (team-innovated, ≥2)

1. **Transfer-learning route** (ResNet50 features + flip TTA) beside the
   classical route, with automatic fallback if PyTorch is unavailable,
   plus an optional fine-tuned Birds model (80.28%) whose 59MB weights
   download separately outside the ZIP.
2. **Automatic model recommendation** from 5-fold CV (F1 tie-break),
   explained in-app.
3. **Export** model-comparison CSV and a Markdown results report;
   batch-prediction CSV.
4. **Top-3 predictions + similar training samples** for an uploaded or
   camera image.
5. **Batch prediction** for multiple uploaded images (camera photo uses
   the same flow).
6. **Tomato diagnosis card**: cause, symptoms, treatment, prevention,
   severity estimate.

## Notes and limitations

- Birds results above use a stratified 80/20 split over the 150 species
  folders provided; say so in the report.
- Default ResNet50 weights are ImageNet-pretrained and frozen; only the
  KNN/SVM/K-Means heads are trained on our data (transfer learning).
  The optional fine-tuned Birds variant additionally fine-tuned layer4
  + the linear head on the training split (10 epochs).
- No real results are pre-filled anywhere. Every number shown is
  computed live from the data you load (or clearly-labelled synthetic
  DEMO data).

## Layout

```
app.py                  the dashboard (run this)
src/theme.py            dashboard styling
src/datasets.py         dataset registry, folder loading/audit, DEMO data, tomato info
src/features.py         classical feature extraction + ResNet sqrt/L2 prep
src/resnet.py           ResNet50 features, frozen + optional fine-tuned birds
                        (lazy torch import, disk cache, weights download)
models/                 optional fine-tuned weights go here (git-ignored)
src/models.py           pipelines, CV/GridSearch, metrics, recommendation, top-3, similar
src/clustering.py       K-Means elbow/silhouette/ARI/NMI/PCA/crosstab
src/plots.py            dashboard figures
data/flowers|tomato|birds/   put downloaded images here (git-ignored)
.feature_cache/         cached ResNet features (created on first run, git-ignored)
```
