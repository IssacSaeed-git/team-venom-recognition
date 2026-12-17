"""K-Means: elbow, silhouette, ARI/NMI, PCA-2D, crosstab.
Scaler/PCA/K-Means are fitted on training features only; test points are assigned after."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .features import SqrtL2


def run_kmeans(X, y, tr, te, kmax=10, seed=42, route="classical"):
    Xtr, Xte, yte = X[tr], X[te], y[te]
    if route in ("resnet", "finetuned"):
        # Cluster on sqrt+L2 ResNet features; PCA only for the 2D plot below.
        scaler = SqrtL2().fit(Xtr)
        Ztr, Zte = scaler.transform(Xtr), scaler.transform(Xte)
        pca_red = None
    else:
        scaler = StandardScaler().fit(Xtr)
        Ztr, Zte = scaler.transform(Xtr), scaler.transform(Xte)
        pca_red = None
    # Reduce very wide classical feature spaces before clustering (train only).
    if route not in ("resnet", "finetuned") and Ztr.shape[1] > 50:
        pca_red = PCA(n_components=min(50, len(tr) - 1), random_state=seed).fit(Ztr)
        Ztr, Zte = pca_red.transform(Ztr), pca_red.transform(Zte)
    kmax = max(2, min(kmax, len(tr) - 1))
    ks, inertias = list(range(1, kmax + 1)), []
    for k in ks:
        inertias.append(float(KMeans(n_clusters=k, n_init=4 if route in ("resnet", "finetuned") else 10,
                                     random_state=seed).fit(Ztr).inertia_))
    k = int(min(max(len(set(y)), 2), kmax))  # one cluster per class (capped by elbow slider)
    model = KMeans(n_clusters=k, n_init=4 if route in ("resnet", "finetuned") else 10,
                   random_state=seed).fit(Ztr)
    clusters = model.predict(Zte)
    sample = min(len(Zte), 3000)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Zte), size=sample, replace=False) if len(Zte) > sample else np.arange(len(Zte))
    sil = (float(silhouette_score(Zte[idx], clusters[idx]))
           if 1 < len(set(clusters[idx])) < len(idx) else float("nan"))
    pca2 = PCA(n_components=2, random_state=seed).fit(Ztr)
    crosstab = pd.crosstab(pd.Series(clusters, name="Cluster"),
                           pd.Series(yte, name="Actual class"))
    majority = {int(c): crosstab.loc[c].idxmax() for c in crosstab.index}
    return {"ks": ks, "inertias": inertias, "k": k, "clusters": clusters,
            "silhouette": sil, "ari": float(adjusted_rand_score(yte, clusters)),
            "nmi": float(normalized_mutual_info_score(yte, clusters)),
            "X2d": pca2.transform(Zte), "centroids2d": pca2.transform(model.cluster_centers_),
            "crosstab": crosstab, "majority": majority,
            "scaler": scaler, "reducer": pca_red, "model": model}


def cluster_of(result, x):
    z = result["scaler"].transform(np.asarray(x, float).reshape(1, -1))
    if result["reducer"] is not None:
        z = result["reducer"].transform(z)
    c = int(result["model"].predict(z)[0])
    return c, result["majority"].get(c, "—")
