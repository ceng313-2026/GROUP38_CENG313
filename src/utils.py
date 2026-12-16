"""Evaluation metrics, cluster summaries, and plotting helpers."""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, precision_recall_fscore_support


def evaluate_clustering(clusters, image_names, scene_map, outlier_label=None):
    """Compare predicted clusters with ground-truth scenes.

    Returns ARI and pairwise precision, recall, and F1.

    When ``outlier_label`` is given, images with that ground-truth label are
    treated as belonging to no scene: each one is its own group for the ARI,
    and two outliers never form a positive pair. Without this, all outliers of
    a subset would wrongly count as one shared scene.
    """
    if outlier_label is not None:
        scene_map = {
            name: (f"__outlier__{name}" if scene_map[name] == outlier_label else scene_map[name])
            for name in image_names
        }
    predicted_map = {
        name: cluster_id
        for cluster_id, cluster in enumerate(clusters)
        for name in cluster
    }

    true_labels = [scene_map[name] for name in image_names]
    pred_labels = [predicted_map[name] for name in image_names]
    ari = adjusted_rand_score(true_labels, pred_labels)

    y_true, y_pred = [], []
    for image1, image2 in combinations(image_names, 2):
        y_true.append(int(scene_map[image1] == scene_map[image2]))
        y_pred.append(int(predicted_map[image1] == predicted_map[image2]))

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    return {
        "ARI": round(ari, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "Pairwise F1": round(f1, 4),
    }


def cluster_composition(clusters, scene_map):
    """Cross-tabulation of predicted clusters versus true scenes."""
    rows = [
        {"Predicted Cluster": cluster_id, "True Scene": scene_map[name]}
        for cluster_id, cluster in enumerate(clusters)
        for name in cluster
    ]
    df = pd.DataFrame(rows)
    return pd.crosstab(df["Predicted Cluster"], df["True Scene"])


def plot_method_comparison(comparison_df, datasets=("Stairs", "Haiper"),
                           metrics=("ARI", "Pairwise F1")):
    """Draw bar charts comparing SIFT and ORB for each requested metric."""
    for metric in metrics:
        x = np.arange(len(datasets))
        width = 0.35
        values = {
            method: [
                comparison_df[
                    (comparison_df["Dataset"] == dataset)
                    & (comparison_df["Method"] == method)
                ][metric].values[0]
                for dataset in datasets
            ]
            for method in ("SIFT", "ORB")
        }
        plt.figure(figsize=(8, 5))
        plt.bar(x - width / 2, values["SIFT"], width, label="SIFT")
        plt.bar(x + width / 2, values["ORB"], width, label="ORB")
        plt.xticks(x, datasets)
        plt.ylabel(metric)
        plt.title(f"SIFT vs ORB - {metric} Comparison")
        plt.legend()
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# Baseline evaluation across validation subsets
# ---------------------------------------------------------------------------

def evaluate_baseline_on_subsets(subsets, methods=("SIFT",), outlier_label="outliers",
                                 verbose=True, **baseline_params):
    """Run and evaluate the baseline on several validation subsets.

    Parameters
    ----------
    subsets : dict
        Maps a subset name (for example ``"stairs"``, ``"imc2023_haiper"`` or
        ``"noisy_subset"``) to a table in the subset schema of ``src.data``.
    methods : sequence of str
        Baseline variants to run (``"SIFT"`` and/or ``"ORB"``).
    outlier_label : str or None
        Ground-truth label of outlier images; see :func:`evaluate_clustering`.
    verbose : bool
        Print one log line per run.
    **baseline_params
        Passed to :func:`src.models.run_baseline` (for example ``min_matches``).

    Returns
    -------
    results : pandas.DataFrame
        One row per subset and method with the subset size, the number of
        ground-truth scenes and predicted clusters, ARI, pairwise precision,
        recall and F1, and the runtime in seconds.
    runs : dict
        Maps ``(subset, method)`` to the raw output of ``run_baseline``, so that
        graphs and clusters can be inspected later.
    """
    from src.data import subset_inputs
    from src.models import run_baseline

    rows, runs = [], {}
    for subset_name, subset_df in subsets.items():
        image_ids, path_lookup, scene_map = subset_inputs(subset_df)
        real_scenes = {s for s in scene_map.values() if s != outlier_label}
        n_outliers = sum(s == outlier_label for s in scene_map.values())

        for method in methods:
            run = run_baseline(image_ids, path_lookup, method=method, **baseline_params)
            metrics = evaluate_clustering(run["clusters"], image_ids, scene_map,
                                          outlier_label=outlier_label)
            row = {
                "Subset": subset_name,
                "Method": method,
                "Images": len(image_ids),
                "Scenes": len(real_scenes),
                "Outliers": n_outliers,
                "Clusters": len(run["clusters"]),
                **metrics,
                "Runtime (s)": round(run["runtime_seconds"], 2),
            }
            rows.append(row)
            runs[(subset_name, method)] = run
            if verbose:
                print(f"[{subset_name} | {method}] images={row['Images']} "
                      f"clusters={row['Clusters']} ARI={row['ARI']:.4f} "
                      f"F1={row['Pairwise F1']:.4f} time={row['Runtime (s)']:.2f}s")

    return pd.DataFrame(rows), runs


def save_results(results_df, path):
    """Save an evaluation table as CSV, creating the parent folder if needed."""
    import os

    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    results_df.to_csv(path, index=False)
    return path
