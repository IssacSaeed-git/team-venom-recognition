"""Dashboard matplotlib figures.""" 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from .theme import CRIMSON, GOLD, GOLD_LIGHT, LILAC, MUTED, NEON, PANEL, TEXT, style_ax

CMAP = LinearSegmentedColormap.from_list("venom", ["#171126", "#5b1a2e", CRIMSON, GOLD])


def comparison_fig(frame):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    metrics = ["Accuracy", "Precision", "Recall", "F1"]
    x = np.arange(len(frame)); w = 0.19
    for i, m in enumerate(metrics):
        ax.bar(x + (i - 1.5) * w, frame[m], width=w, label=m,
               color=[GOLD, CRIMSON, LILAC, NEON][i], edgecolor="#050505")
    ax.set_xticks(x); ax.set_xticklabels(frame["Model"], color=TEXT)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    style_ax(ax, "Model comparison — held-out test set")
    ax.legend(facecolor=PANEL, labelcolor=TEXT, framealpha=.9, ncol=4, loc="lower left")
    fig.tight_layout(); return fig


def confusion_fig(matrix, labels, model):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap=CMAP, xticklabels=labels, yticklabels=labels,
                ax=ax, cbar_kws={"label": "Count"}, annot_kws={"color": TEXT})
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", color=TEXT)
    plt.setp(ax.get_yticklabels(), rotation=0, color=TEXT)
    style_ax(ax, f"Confusion matrix — {model}"); ax.grid(False)
    fig.tight_layout(); return fig


def elbow_fig(ks, inertias, chosen_k):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, inertias, marker="o", color=GOLD, markerfacecolor=CRIMSON, linewidth=2.5)
    ax.axvline(chosen_k, color=NEON, linestyle="--", label=f"chosen K={chosen_k}")
    ax.set_xlabel("K"); ax.set_ylabel("Inertia")
    style_ax(ax, "K-Means elbow method")
    ax.legend(facecolor=PANEL, labelcolor=TEXT)
    fig.tight_layout(); return fig


def pca_clusters_fig(X2d, clusters, centroids2d):
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    sc = ax.scatter(X2d[:, 0], X2d[:, 1], c=clusters, cmap="viridis", s=24, alpha=.85, edgecolors="none")
    ax.scatter(centroids2d[:, 0], centroids2d[:, 1], marker="X", s=220, color=CRIMSON,
               edgecolors=GOLD_LIGHT, linewidths=1.2, label="centroids")
    ax.set_xlabel("Principal component 1"); ax.set_ylabel("Principal component 2")
    style_ax(ax, "K-Means clusters — PCA projection (test set)")
    cb = fig.colorbar(sc, ax=ax, label="Cluster"); cb.ax.yaxis.label.set_color(MUTED)
    cb.ax.tick_params(colors=TEXT)
    ax.legend(facecolor=PANEL, labelcolor=TEXT)
    fig.tight_layout(); return fig


def class_counts_fig(counts):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    labels = list(counts); vals = [counts[k] for k in labels]
    colours = [GOLD, CRIMSON, LILAC, NEON, GOLD_LIGHT] * (len(labels) // 5 + 1)
    ax.bar(labels, vals, color=colours[:len(labels)], edgecolor="#050505")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", color=TEXT)
    ax.set_ylabel("Images")
    style_ax(ax, "Class distribution")
    fig.tight_layout(); return fig
