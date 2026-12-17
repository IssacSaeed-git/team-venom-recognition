"""Classifiers with the doctor's method: split first, scaler/PCA inside Pipeline
(fit on train only), 5-fold CV, macro metrics, confusion matrix, report."""
import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from .features import BlockPCA, SqrtL2

ALGORITHMS = ["KNN", "SVM", "Compare All"]


def split_first(X, y, test_size=0.2, seed=42):
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)
    return tr, te


def _prep(dataset_key, n_train, n_features, demo=False, route="classical"):
    if demo:
        return StandardScaler()
    if route in ("resnet", "finetuned"):
        return SqrtL2()  # no scaler/PCA on ResNet features (see features.SqrtL2)
    if dataset_key == "tomato":
        return BlockPCA(n_components=80)
    # cap for the smallest CV fold too (4/5 of train), not just the full train set
    n = max(2, min(100, int(0.8 * n_train) - 1, n_features))
    return Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=n, random_state=42))])


def _svm(dataset_key, route, gamma=None):
    """Winning defaults: tomato SVM RBF C=10; ResNet flowers SVM RBF C=3
    gamma=0.5xscale; ResNet birds LinearSVM C=3 (flip-augmented, see
    train_classifiers). Classical flowers/birds keep plain SVC."""
    if route in ("resnet", "finetuned") and dataset_key == "birds":
        return LinearSVC(C=3, max_iter=5000, random_state=42)
    if route == "resnet" and dataset_key == "flowers":
        return SVC(C=3, gamma=gamma if gamma else "scale", random_state=42)
    if dataset_key == "tomato":
        return SVC(C=10, random_state=42)
    return SVC(random_state=42)


def model_zoo(dataset_key, n_train, n_features, knn_k=5, demo=False,
              route="classical", gamma=None):
    prep = lambda: _prep(dataset_key, n_train, n_features, demo, route)
    return {
        "KNN": (Pipeline([("prep", prep()),
                          # brute force: ball/kd trees are catastrophic in 2048-d
                          ("clf", KNeighborsClassifier(
                              n_neighbors=knn_k,
                              algorithm="brute" if route in ("resnet", "finetuned") else "auto"))]),
                {"clf__n_neighbors": [3, 5, 7, 11], "clf__weights": ["uniform", "distance"]}),
        "SVM": (Pipeline([("prep", prep()),
                          ("clf", _svm(dataset_key, route, gamma))]),
                {"clf__C": [0.1, 1, 3, 10]} if route in ("resnet", "finetuned") else
                {"clf__kernel": ["linear", "rbf", "poly", "sigmoid"],
                 "clf__C": [0.1, 1, 10], "clf__gamma": ["scale", "auto"]}),
        "GaussianNB": (Pipeline([("prep", prep()),
                                 ("clf", GaussianNB())]),
                       {"clf__var_smoothing": [1e-9, 1e-6, 1e-3]}),
        "Logistic Regression": (Pipeline([("prep", prep()),
                                          ("clf", LogisticRegression(max_iter=2000))]),
                                {"clf__C": [0.1, 1, 10]}),
    }


def train_classifiers(X, y, tr, te, names, dataset_key, tune=False, knn_k=5,
                      demo=False, route="classical", X_flip=None):
    """X is the per-image feature matrix (for ResNet: flip-averaged features).
    Birds+ResNet SVM additionally uses X_flip: trained on orig+flipped rows,
    predictions average the decision scores of both views (round-2 winner)."""
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    labels = sorted(set(y))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gamma = None
    if route == "resnet" and dataset_key == "flowers":
        rep_var = float(SqrtL2().fit_transform(Xtr).var())
        gamma = 0.5 / (X.shape[1] * rep_var)  # gamma = 0.5 x 'scale'
    zoo = model_zoo(dataset_key, len(tr), X.shape[1], knn_k, demo, route, gamma)
    birds_flip_svm = route in ("resnet", "finetuned") and dataset_key == "birds" and X_flip is not None
    results = []
    for name in names:
        pipe, grid = zoo[name]
        t0 = time.perf_counter()
        if name == "SVM" and birds_flip_svm and not tune:
            # X here is flip-averaged; recover orig/flip views for augmentation:
            # caller passes X_orig in X and X_flip separately for birds.
            Xo_tr, Xf_tr = X[tr], X_flip[tr]
            fold_acc = []
            for ftr, fva in cv.split(Xo_tr, ytr):
                est_f = model_zoo(dataset_key, len(ftr), X.shape[1], knn_k,
                                  demo, route)["SVM"][0]
                est_f.fit(np.vstack([Xo_tr[ftr], Xf_tr[ftr]]),
                          np.concatenate([ytr[ftr], ytr[ftr]]))
                d = (est_f.decision_function(Xo_tr[fva])
                     + est_f.decision_function(Xf_tr[fva]))
                fold_acc.append(accuracy_score(
                    ytr[fva], est_f.classes_[np.argmax(d, axis=1)]))
            cv_mean, cv_std = float(np.mean(fold_acc)), float(np.std(fold_acc))
            est = pipe.fit(np.vstack([Xo_tr, Xf_tr]),
                           np.concatenate([ytr, ytr]))
            d = est.decision_function(X[te]) + est.decision_function(X_flip[te])
            pred = est.classes_[np.argmax(d, axis=1)]
            best = {"C": 3, "flip": "augmented train + decision-average"}
            results.append({
                "Model": name, "estimator": est, "predictions": pred,
                "Accuracy": accuracy_score(yte, pred),
                "Precision": precision_score(yte, pred, average="macro", zero_division=0),
                "Recall": recall_score(yte, pred, average="macro", zero_division=0),
                "F1": f1_score(yte, pred, average="macro", zero_division=0),
                "CV accuracy": cv_mean, "CV std": cv_std,
                "Training time (sec)": time.perf_counter() - t0,
                "Best parameters": best, "flip_decision_avg": True,
                "matrix": confusion_matrix(yte, pred, labels=labels),
                "report": classification_report(yte, pred, labels=labels,
                                                output_dict=True, zero_division=0),
            })
            continue
        if birds_flip_svm:  # non-SVM birds models: flip-averaged features
            Mtr, Mte = (X[tr] + X_flip[tr]) / 2, (X[te] + X_flip[te]) / 2
        else:
            Mtr, Mte = Xtr, Xte
        if tune:
            search = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy", n_jobs=-1)
            search.fit(Mtr, ytr)
            est, best = search.best_estimator_, search.best_params_
            cv_mean = float(search.best_score_)
            cv_std = float(search.cv_results_["std_test_score"][search.best_index_])
        else:
            scores = cross_validate(pipe, Mtr, ytr, cv=cv, scoring="accuracy", n_jobs=-1)
            cv_mean, cv_std = float(scores["test_score"].mean()), float(scores["test_score"].std())
            est, best = pipe.fit(Mtr, ytr), {}
        pred = est.predict(Mte)
        results.append({
            "Model": name, "estimator": est, "predictions": pred,
            "Accuracy": accuracy_score(yte, pred),
            "Precision": precision_score(yte, pred, average="macro", zero_division=0),
            "Recall": recall_score(yte, pred, average="macro", zero_division=0),
            "F1": f1_score(yte, pred, average="macro", zero_division=0),
            "CV accuracy": cv_mean, "CV std": cv_std,
            "Training time (sec)": time.perf_counter() - t0,
            "Best parameters": {k.replace("clf__", ""): v for k, v in best.items()},
            "matrix": confusion_matrix(yte, pred, labels=labels),
            "report": classification_report(yte, pred, labels=labels, output_dict=True, zero_division=0),
        })
    return results


def recommend(results):
    """Bonus: automatic recommendation — highest CV accuracy, F1 as tie-break."""
    best = max(results, key=lambda r: (r["CV accuracy"], r["F1"]))
    return best, (f"Recommended: {best['Model']} — highest 5-fold CV accuracy "
                  f"({best['CV accuracy']:.3f} ± {best['CV std']:.3f}) with test F1 {best['F1']:.3f}. "
                  "CV is used for selection so the test set stays an honest final check.")


def predict_topk(estimator, x, k=3):
    x = np.asarray(x, float).reshape(1, -1)
    if hasattr(estimator, "predict_proba"):
        scores = estimator.predict_proba(x)[0]
    else:
        s = estimator.decision_function(x)[0]
        e = np.exp(s - s.max()); scores = e / e.sum()
    classes = list(estimator.classes_)
    order = np.argsort(scores)[::-1][:k]
    return [(classes[i], float(scores[i])) for i in order]


def similar_samples(estimator, X_train, y_train, x, k=4):
    """Nearest training samples in the pipeline's prepared space (bonus)."""
    prep = estimator.named_steps.get("prep") if hasattr(estimator, "named_steps") else None
    A = prep.transform(X_train) if prep is not None else np.asarray(X_train, float)
    q = prep.transform(np.asarray(x, float).reshape(1, -1))[0] if prep is not None else np.asarray(x, float)
    d = np.linalg.norm(A - q, axis=1)
    idx = np.argsort(d)[:k]
    return [(int(i), y_train[i], float(1.0 / (1.0 + d[i]))) for i in idx]


def predict_topk_flip(estimator, x, x_flip, k=3):
    """Top-k averaging decision scores of a photo and its mirror image."""
    d = (estimator.decision_function(np.asarray(x, float).reshape(1, -1))[0]
         + estimator.decision_function(np.asarray(x_flip, float).reshape(1, -1))[0])
    e = np.exp(d - d.max()); scores = e / e.sum()
    classes = list(estimator.classes_)
    order = np.argsort(scores)[::-1][:k]
    return [(classes[i], float(scores[i])) for i in order]
