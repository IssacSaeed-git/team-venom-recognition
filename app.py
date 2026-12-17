"""Team Venom — merged Recognition dashboard.

One dashboard for the three datasets: Flowers, PlantVillage Tomato, Birds.
Choose the dataset first, then the algorithm (KNN / SVM / K-Means / Compare All).
New-data prediction by image upload or camera photo, side by side.

Run:  pip install -r requirements.txt
      streamlit run app.py
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.clustering import cluster_of, run_kmeans
from src.datasets import DATASETS, DISEASE_INFO, class_counts, demo_data, demo_feature_from_image, load_images, scan_folder
from src.download import download_from_kaggle
from src.features import EXTRACTORS, FEATURE_NOTES, extract_batch, yellow_brown_share
from src.models import (predict_topk, predict_topk_flip, recommend,
                        similar_samples, split_first, train_classifiers)
from src.resnet import (ResNetUnavailable, extract_pair_cached, feature_pair,
                        finetune_classes_match, finetune_head_logits)
from src.plots import class_counts_fig, comparison_fig, confusion_fig, elbow_fig, pca_clusters_fig
from src.theme import inject_css, metric_card

st.set_page_config(page_title="Team Venom — Recognition", page_icon="👑", layout="wide")
inject_css()
BASE = Path(__file__).resolve().parent

# ---------------- sidebar: dataset first, then algorithm ----------------
with st.sidebar:
    st.markdown("## 👑 Team Venom")
    st.caption("Recognition Dashboard · Pattern Recognition")
    st.markdown("### 1 · Dataset")
    ds_key = st.radio("Dataset", list(DATASETS), format_func=lambda k: DATASETS[k]["name"],
                      label_visibility="collapsed")
    st.markdown("### 2 · Algorithm")
    algorithm = st.radio("Algorithm", ["KNN", "SVM", "K-Means", "Compare All"],
                         index=3, label_visibility="collapsed")
    st.markdown("### 3 · Data source")
    source = st.radio("Data source",
                      ["Real dataset folder", "Download from Kaggle",
                       "DEMO (synthetic preview)"],
                      index=2 if st.query_params.get("demo") == "1" else 0,
                      label_visibility="collapsed")
    demo = source.startswith("DEMO")
    from_kaggle = source == "Download from Kaggle"
    st.markdown("### 4 · Feature source")
    if ds_key == "tomato":
        st.caption("Classical HSV + LBP features (best for tomato leaves).")
        route = "classical"
    else:
        options = ["ResNet50 transfer (recommended)"]
        if ds_key == "birds":
            options.append("ResNet50 fine-tuned (optional, birds)")
        options.append("Classical (fallback)")
        feat = st.radio("Feature source", options,
                        label_visibility="collapsed", disabled=demo)
        route = ("finetuned" if "fine-tuned" in feat else
                 "resnet" if feat.startswith("ResNet") else "classical")
        if demo:
            route = "classical"
        if route in ("resnet", "finetuned"):
            st.caption("First ResNet run downloads ~98MB weights (internet "
                       "needed once) and extracts features for every image — "
                       "this can take a while; results are cached afterwards.")
        if route == "finetuned":
            st.caption("Optional bonus: fine-tuned birds model (80.28% vs "
                       "75.69% frozen). Needs extra 59MB weights, downloaded "
                       "once or placed in models/; if unavailable the app "
                       "falls back to the frozen route automatically.")
    folder = st.text_input("Dataset folder", DATASETS[ds_key]["folder"], disabled=demo)
    if from_kaggle:
        _root = BASE / folder if not Path(folder).is_absolute() else Path(folder)
        if scan_folder(_root):
            st.caption("✅ Dataset already downloaded in the folder — "
                       "press Train & Compare.")
        else:
            _sizes = {"flowers": "~225MB", "tomato": "~2GB", "birds": "~2.8GB"}
            st.caption(f"Download this dataset straight from Kaggle "
                       f"({_sizes[ds_key]}, internet needed once); it is "
                       f"organised into the folder automatically.")
            if st.button("⬇️ Download dataset from Kaggle"):
                with st.spinner("Downloading from Kaggle and organising "
                                "the folders — this can take a while…"):
                    try:
                        _classes, _total = download_from_kaggle(ds_key, _root)
                        st.success(f"Done: {_total} images in {_classes} "
                                   f"classes. Now press Train & Compare.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Kaggle download failed: {exc}")
    max_per_class = st.slider("Max images per class (speed cap)", 20, 1000,
                              60 if ds_key == "birds" else 400, 20, disabled=demo)
    knn_k = st.slider("K neighbours (KNN, untuned)", 1, 21, 5, 2)
    tune = st.checkbox("Hyperparameter tuning (GridSearchCV, slower)", value=False)
    kmax = st.slider("Maximum K for elbow curve", 3, 15, 10)
    train_clicked = st.button("▶  Train & Compare", type="primary")
    st.caption("⬆️ Results, upload and camera appear only after this button.")
    st.caption("Test split: 20% · CV: 5-fold · random_state=42")
    st.caption("No data leakage: split before any fitted transform.")
    st.caption("Prediction: upload an image or use the camera.")

meta = DATASETS[ds_key]
state_key = f"{ds_key}|{'demo' if demo else folder}|{max_per_class}|{route}"

# ---------------- header ----------------
st.title(f"{meta['short']} Recognition Dashboard")
st.caption("Pattern Recognition · KNN · K-Means · SVM · Compare All · Team Venom")
if demo:
    st.markdown('<div class="venom-demo">⚠️ DEMO MODE — synthetic feature data for UI preview only. '
                'These numbers are NOT real results and must not be used in the report or screenshots.</div>',
                unsafe_allow_html=True)
feat_note = ("ResNet50 fine-tuned features (2048-d, sqrt+L2, flip TTA)"
             if route == "finetuned" else
             "ResNet50 transfer features (2048-d, sqrt+L2, flip TTA)"
             if route == "resnet" else FEATURE_NOTES[ds_key])
st.markdown(f'<span class="venom-badge">{meta["name"]}</span> '
            f'<span class="venom-badge">Features: {feat_note}</span>', unsafe_allow_html=True)
if meta.get("note"):
    st.info(meta["note"])

# ---------------- dataset status / preview ----------------
scanned = {} if demo else scan_folder(BASE / folder if not Path(folder).is_absolute() else folder)
if demo:
    _, demo_y, demo_classes = demo_data(ds_key)
    st.subheader("Dataset preview — DEMO synthetic classes")
    st.pyplot(class_counts_fig(class_counts(demo_y)))
elif scanned:
    counts = {k: min(len(v), max_per_class) for k, v in scanned.items()}
    st.subheader(f"Dataset preview — {sum(counts.values())} images in {len(counts)} classes (capped)")
    st.pyplot(class_counts_fig(counts))
    cols = st.columns(min(5, len(scanned)))
    for i, (label, files) in enumerate(list(scanned.items())[:5]):
        with cols[i % len(cols)]:
            try:
                st.image(str(files[0]), caption=f"{label} ({len(files)} files)", width="stretch")
            except Exception:
                st.caption(f"{label} ({len(files)} files)")
else:
    st.warning("No dataset found yet — training needs the data "
               "(or switch to DEMO mode in the sidebar to preview the interface).")

# ---------------- training ----------------
if train_clicked:
    try:
        bar = st.progress(0.0, text="Preparing…")
        def prog(frac, text):
            bar.progress(min(frac, 1.0), text=text)
        X_flip, used_route = None, route
        if demo:
            X, y, _ = demo_data(ds_key)
            paths, images, errors = [], [], []
            used_route = "classical"
        else:
            root = BASE / folder if not Path(folder).is_absolute() else Path(folder)
            paths, y, images, errors = load_images(root, max_per_class, prog)
            if len(y) < 20 or len(set(y)) < 2:
                raise ValueError(f"Only {len(y)} usable images in {len(set(y))} classes — "
                                 "check the dataset folder, or use DEMO mode.")
            if route in ("resnet", "finetuned"):
                variant = "finetuned" if route == "finetuned" else "frozen"
                try:
                    X_orig, X_flip = extract_pair_cached(
                        images, paths, ds_key, BASE, prog, variant=variant)
                except ResNetUnavailable as exc:
                    st.warning(f"⚠️ {exc}")
                    X_orig = None
                    if variant == "finetuned":  # fall back to frozen first
                        try:
                            X_orig, X_flip = extract_pair_cached(
                                images, paths, ds_key, BASE, prog)
                            used_route = "resnet"
                        except ResNetUnavailable as exc2:
                            st.warning(f"⚠️ {exc2}")
                    if X_orig is None:
                        st.warning("Falling back to classical features "
                                   "for this run.")
                        used_route, X_flip = "classical", None
                        X = extract_batch(images, ds_key, prog)
                if X_orig is not None:
                    # flowers: flip-averaged features; birds: orig + flip views
                    X = (X_orig + X_flip) / 2 if ds_key == "flowers" else X_orig
            else:
                X = extract_batch(images, ds_key, prog)
        tr, te = split_first(X, y)  # stratified 80/20 BEFORE any fitted transform
        names = {"KNN": ["KNN"], "SVM": ["SVM"], "K-Means": [],
                 "Compare All": ["KNN", "SVM", "GaussianNB", "Logistic Regression"]}[algorithm]
        results = (train_classifiers(X, y, tr, te, names, ds_key, tune=tune,
                                     knn_k=knn_k, demo=demo, route=used_route,
                                     X_flip=X_flip)
                   if names else [])
        cluster_X = (X + X_flip) / 2 if (used_route in ("resnet", "finetuned")
                                         and ds_key == "birds") else X
        # Optional fine-tuned head, evaluated honestly on the test split and
        # shown separately — it is NOT one of the comparison models above.
        ft_head = None
        if used_route == "finetuned" and finetune_classes_match(sorted(set(y))):
            try:
                from sklearn.metrics import (accuracy_score,
                                             classification_report,
                                             confusion_matrix, f1_score,
                                             precision_score, recall_score)
                classes = sorted(set(y))
                logits, ft_meta = finetune_head_logits(X[te], X_flip[te], BASE)
                pred = [classes[i] for i in np.argmax(logits, axis=1)]
                ft_head = {
                    "Accuracy": accuracy_score(y[te], pred),
                    "Precision": precision_score(y[te], pred, average="macro", zero_division=0),
                    "Recall": recall_score(y[te], pred, average="macro", zero_division=0),
                    "F1": f1_score(y[te], pred, average="macro", zero_division=0),
                    "best_val": ft_meta.get("best_val"),
                    "matrix": confusion_matrix(y[te], pred, labels=classes),
                    "report": classification_report(y[te], pred, labels=classes,
                                                    output_dict=True, zero_division=0),
                }
            except Exception as exc:
                st.warning(f"⚠️ Fine-tuned head unavailable ({exc}); "
                           "comparison models above are unaffected.")
        cluster = run_kmeans(cluster_X, y, tr, te, kmax=kmax, route=used_route)
        bar.progress(1.0, text="Done")
        st.session_state["bundle"] = {
            "key": state_key, "ds_key": ds_key, "demo": demo, "X": X, "y": y, "tr": tr, "te": te,
            "paths": paths, "images": images, "errors": errors, "results": results,
            "cluster": cluster, "algorithm": algorithm, "route": used_route,
            "X_flip": X_flip, "finetune_head": ft_head,
        }
    except Exception as exc:
        st.error(f"Training failed: {exc}")

bundle = st.session_state.get("bundle")
if bundle and bundle["key"] != state_key:
    st.info("Dataset/source changed since the last training run — press **Train & Compare** again.")
    bundle = None

if bundle:
    results, cluster, y = bundle["results"], bundle["cluster"], bundle["y"]
    if bundle["demo"]:
        st.markdown('<div class="venom-demo">⚠️ DEMO results below — synthetic data, not real model performance.</div>',
                    unsafe_allow_html=True)
    st.caption(f"Train {len(bundle['tr'])} · Test {len(bundle['te'])} · Classes {len(set(y))} · "
               f"Features {bundle['X'].shape[1]} · Skipped files {len(bundle['errors'])}")

    if results:
        best, advice = recommend(results)
        c1, c2, c3, c4 = st.columns(4)
        with c1: metric_card("Accuracy", f"{best['Accuracy']:.3f}", f"▲ best: {best['Model']}")
        with c2: metric_card("Precision", f"{best['Precision']:.3f}", "macro · test set")
        with c3: metric_card("Recall", f"{best['Recall']:.3f}", "macro · test set")
        with c4: metric_card("F1-score", f"{best['F1']:.3f}", f"CV {best['CV accuracy']:.3f} ± {best['CV std']:.3f} (5-fold)")
        st.success("🏆 " + advice)

        frame = pd.DataFrame([{k: r[k] for k in
                               ("Model", "Accuracy", "Precision", "Recall", "F1",
                                "CV accuracy", "CV std", "Training time (sec)")} for r in results])
        left, right = st.columns([1.15, 1])
        with left:
            st.subheader("Model comparison")
            st.pyplot(comparison_fig(frame))
            st.dataframe(frame.style.format(precision=4), width="stretch")
        with right:
            chosen = st.selectbox("Detailed results for", [r["Model"] for r in results],
                                  index=[r["Model"] for r in results].index(best["Model"]))
            r = next(x for x in results if x["Model"] == chosen)
            st.pyplot(confusion_fig(r["matrix"], sorted(set(y)), chosen))
            st.caption(f"Cross-validation: {r['CV accuracy']:.3f} ± {r['CV std']:.3f} (5-fold, train only)")
            if r["Best parameters"]:
                st.write("Best parameters:", r["Best parameters"])
        st.subheader("Classification report")
        st.dataframe(pd.DataFrame(r["report"]).T.style.format(precision=3), width="stretch")

        # Bonus: export results + report
        d1, d2 = st.columns(2)
        with d1:
            st.download_button("⬇️ Export results (CSV)", frame.to_csv(index=False).encode(),
                               f"{ds_key}_model_comparison.csv", "text/csv")
        with d2:
            report_md = (f"# Team Venom — {meta['short']} results\n\n"
                         f"{'DEMO SYNTHETIC DATA — NOT REAL RESULTS\n\n' if bundle['demo'] else ''}"
                         f"Features: {bundle.get('route', 'classical')}. "
                         f"Split: stratified 80/20, random_state=42, split before fitted transforms. "
                         f"CV: 5-fold on train only.\n\n{frame.to_markdown(index=False)}\n\n{advice}\n")
            st.download_button("⬇️ Export report (Markdown)", report_md.encode(),
                               f"{ds_key}_report.md", "text/markdown")

    if bundle.get("finetune_head"):
        ft = bundle["finetune_head"]
        st.divider()
        st.subheader("Bonus — ResNet50 fine-tuned head (birds)")
        st.caption("Optional extra: layer4 + linear head fine-tuned for 10 epochs "
                   "on the training split. Shown separately from the KNN/SVM "
                   "comparison above — this is not an SVM/KNN result. "
                   f"Checkpoint selection validation: {ft['best_val']:.1%}."
                   if ft.get("best_val") else
                   "Optional extra, shown separately from the comparison above.")
        f1c, f2c, f3c, f4c = st.columns(4)
        with f1c: metric_card("Accuracy", f"{ft['Accuracy']:.3f}", "fine-tuned head · test set")
        with f2c: metric_card("Precision", f"{ft['Precision']:.3f}", "macro · test set")
        with f3c: metric_card("Recall", f"{ft['Recall']:.3f}", "macro · test set")
        with f4c: metric_card("F1-score", f"{ft['F1']:.3f}", "macro · test set")
        st.pyplot(confusion_fig(ft["matrix"], sorted(set(y)),
                                "Fine-tuned head (bonus)"))

    # ---------------- K-Means ----------------
    st.divider()
    st.subheader(f"K-Means clustering (K={cluster['k']})")
    st.caption("Clustering is unsupervised — judged by silhouette / ARI / NMI, not classification accuracy.")
    k1, k2, k3, k4 = st.columns(4)
    with k1: metric_card("Silhouette", f"{cluster['silhouette']:.3f}", "test set sample")
    with k2: metric_card("ARI", f"{cluster['ari']:.3f}", "vs true labels")
    with k3: metric_card("NMI", f"{cluster['nmi']:.3f}", "vs true labels")
    with k4: metric_card("Clusters", str(cluster["k"]), "one per class")
    e1, e2 = st.columns(2)
    with e1: st.pyplot(elbow_fig(cluster["ks"], cluster["inertias"], cluster["k"]))
    with e2: st.pyplot(pca_clusters_fig(cluster["X2d"], cluster["clusters"], cluster["centroids2d"]))
    st.write("**Clusters vs actual class (test set)**")
    st.dataframe(cluster["crosstab"], width="stretch")

    # ---------------- new-image prediction: upload | camera ----------------
    st.divider()
    st.subheader("Predict a new image — upload or camera")
    st.caption("Both options run the exact same prediction flow: top-3, K-Means cluster, "
               "similar samples, and the tomato diagnosis card where relevant.")
    col_upload, col_camera = st.columns(2)
    with col_upload:
        st.markdown("#### 📤 Upload image(s)")
        uploads = st.file_uploader("Drop image(s) here — PNG / JPG (batch supported)",
                                   type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    with col_camera:
        st.markdown("#### 📷 Camera")
        camera_photo = st.camera_input("Take a photo with the camera")
    items = [(up.name, Image.open(io.BytesIO(up.getvalue())).convert("RGB")) for up in (uploads or [])]
    if camera_photo is not None:
        items.append(("camera photo", Image.open(io.BytesIO(camera_photo.getvalue())).convert("RGB")))
    if items:
        rows = []
        for name, image in items:
            x_flip = None
            if bundle["demo"]:
                x = demo_feature_from_image(image)
            elif bundle.get("route") in ("resnet", "finetuned"):
                try:
                    xo, xf = feature_pair(
                        image,
                        variant="finetuned" if bundle["route"] == "finetuned"
                        else "frozen", base_dir=BASE)
                except ResNetUnavailable as exc:
                    st.error(str(exc)); break
                x_flip = xf
                x = (xo + xf) / 2 if ds_key == "flowers" else xo
            else:
                x = EXTRACTORS[ds_key](image)
            cluster_x = (x + x_flip) / 2 if (bundle.get("route") in ("resnet", "finetuned")
                                             and ds_key == "birds") else x
            c_id, c_majority = cluster_of(cluster, cluster_x)
            if results:
                est = best["estimator"]
                if bundle.get("finetune_head") and x_flip is not None:
                    # prediction uses the fine-tuned head (the bonus model)
                    _logits, _ = finetune_head_logits(x[None], x_flip[None], BASE)
                    _e = np.exp(_logits[0] - _logits[0].max())
                    _probs = _e / _e.sum()
                    _classes = sorted(set(y))
                    topk = [(_classes[i], float(_probs[i]))
                            for i in np.argsort(_probs)[::-1][:3]]
                elif best.get("flip_decision_avg") and x_flip is not None:
                    topk = predict_topk_flip(est, x, x_flip, k=3)
                elif bundle.get("route") in ("resnet", "finetuned") and ds_key == "birds":
                    topk = predict_topk(est, (x + x_flip) / 2, k=3)
                else:
                    topk = predict_topk(est, x, k=3)
                label, conf = topk[0]
                rows.append({"file": name, "prediction": label, "confidence": round(conf, 4),
                             "cluster": c_id, "cluster majority": c_majority})
                col_img, col_res = st.columns([1, 1.4])
                with col_img:
                    st.image(image, caption=name, width="stretch")
                with col_res:
                    st.markdown(f'<div class="venom-pred">Predicted: {label} — {conf:.0%} confidence</div>',
                                unsafe_allow_html=True)
                    st.write("Top-3:", " · ".join(f"{l} {p:.1%}" for l, p in topk))
                    st.write(f"K-Means cluster: **{c_id}** (mostly *{c_majority}*)")
                    if ds_key == "tomato" and label in DISEASE_INFO:
                        info = DISEASE_INFO[label]
                        share = yellow_brown_share(image)
                        severity = "healthy" if label == "healthy" else (
                            "mild" if share < .10 else "moderate" if share < .30 else "severe")
                        st.write(f"**Severity (colour estimate):** {severity} "
                                 f"(yellow/brown share {share:.0%})")
                        st.write(f"**Cause:** {info['cause']}")
                        st.write(f"**Symptoms:** {info['symptoms']}")
                        st.write(f"**Treatment:** {info['treatment']}")
                        st.write(f"**Prevention:** {info['prevention']}")
                        st.caption("General agricultural information for study only — consult an agronomist.")
                    if bundle.get("route") in ("resnet", "finetuned") and ds_key == "birds" \
                            and not best.get("flip_decision_avg"):
                        Xsim = (bundle["X"] + bundle["X_flip"]) / 2
                        sims = similar_samples(est, Xsim[bundle["tr"]],
                                               y[bundle["tr"]], (x + x_flip) / 2, k=4)
                    else:
                        sims = similar_samples(est, bundle["X"][bundle["tr"]],
                                               y[bundle["tr"]], x, k=4)
                    st.write("**Similar training samples:**",
                             " · ".join(f"{lab} ({sim:.0%})" for _, lab, sim in sims))
                    if bundle["images"]:
                        scols = st.columns(4)
                        for scol, (idx, lab, sim) in zip(scols, sims):
                            with scol:
                                st.image(bundle["images"][bundle["tr"][idx]],
                                         caption=f"{lab} · {sim:.0%}", width="stretch")
            else:
                rows.append({"file": name, "prediction": f"cluster {c_id}",
                             "confidence": None, "cluster": c_id, "cluster majority": c_majority})
                st.image(image, caption=name, width=280)
                st.markdown(f'<div class="venom-pred">K-Means cluster: {c_id} '
                            f'(mostly {c_majority})</div>', unsafe_allow_html=True)
        if len(rows) > 1:
            st.subheader("Batch prediction results")
            batch = pd.DataFrame(rows)
            st.dataframe(batch, width="stretch")
            st.download_button("⬇️ Download batch predictions (CSV)",
                               batch.to_csv(index=False).encode(), "batch_predictions.csv", "text/csv")
else:
    st.subheader("▶ Start here — 3 steps")
    st.markdown(
        "1. **Pick the dataset and algorithm** in the sidebar (left).\n"
        "2. **Pick the data source:** `Real dataset folder` if the images are already "
        "on this computer, `Download from Kaggle` to fetch them automatically, "
        "or `DEMO (synthetic preview)` to try the interface now.\n"
        "3. **Press ▶ Train & Compare** in the sidebar. Choosing alone shows no results — "
        "metrics, charts, upload and camera all appear after training finishes."
    )
    if not demo and not scanned:
        st.warning("⚠️ You are on **Real dataset folder** but that folder is empty, so training "
                   "cannot run yet. For a quick trial, switch **Data source → DEMO** in the "
                   "sidebar, then press **▶ Train & Compare**.")
    # Show upload | camera up front (disabled) so it is obvious both exist;
    # they unlock in the prediction section once a model is trained.
    st.divider()
    st.subheader("Predict a new image — upload or camera")
    st.caption("🔒 Locked until you press **▶ Train & Compare** — then upload and camera "
               "both unlock here and run the same prediction flow.")
    col_upload, col_camera = st.columns(2)
    with col_upload:
        st.markdown("#### 📤 Upload image(s)")
        st.file_uploader("Drop image(s) here — PNG / JPG (batch supported)",
                         type=["jpg", "jpeg", "png"], accept_multiple_files=True,
                         disabled=True, key="upload_locked")
    with col_camera:
        st.markdown("#### 📷 Camera")
        st.camera_input("Take a photo with the camera", disabled=True, key="camera_locked")

st.divider()
st.caption("Bonus features: automatic model recommendation · export results/report · top-3 + similar samples · "
           "batch prediction · tomato cause/treatment/severity.  ·  Team Venom.")
