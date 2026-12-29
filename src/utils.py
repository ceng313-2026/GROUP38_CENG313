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


def writable_dir(preferred, fallback):
    """Return ``preferred`` if files can be written there, otherwise ``fallback``.

    Used for the output folders of the notebook: on a read-only copy of the
    shared data folder (for example a Drive folder shared as viewer), results
    are written to ``fallback`` instead, so every cell still runs.
    """
    import os
    import tempfile

    try:
        os.makedirs(preferred, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=preferred):
            pass
        return preferred
    except OSError:
        os.makedirs(fallback, exist_ok=True)
        print(f"{preferred} is not writable; outputs are saved to {fallback}.")
        return fallback


# ---------------------------------------------------------------------------
# Graph diagnostics: false cross-scene edges and merges
# ---------------------------------------------------------------------------

def _is_same_scene(scene1, scene2, outlier_label="outliers"):
    """True when two ground-truth labels denote the same real scene."""
    return scene1 == scene2 and scene1 != outlier_label


def graph_error_statistics(adjacency, image_ids, clusters, scene_map, outlier_label="outliers"):
    """Count the errors of a match graph and of its clustering.

    Returns
    -------
    dict
        - ``Edges``: number of graph edges.
        - ``False Edges``: edges that connect images of different scenes, or an
          outlier with any other image (cross-scene false positives).
        - ``False Edge Rate``: ``False Edges / Edges``.
        - ``Merged Clusters``: predicted clusters that contain images of two or
          more different real scenes (false scene merges).
        - ``Attached Outliers``: outlier images placed in a cluster together
          with at least one other image.
    """
    adjacency = np.asarray(adjacency)
    rows, cols = np.nonzero(np.triu(adjacency, k=1))
    false_edges = sum(
        not _is_same_scene(scene_map[image_ids[i]], scene_map[image_ids[j]], outlier_label)
        for i, j in zip(rows, cols)
    )

    merged, attached = 0, 0
    for cluster in clusters:
        scenes = {scene_map[name] for name in cluster} - {outlier_label}
        merged += len(scenes) >= 2
        if len(cluster) > 1:
            attached += sum(scene_map[name] == outlier_label for name in cluster)

    n_edges = len(rows)
    return {
        "Edges": n_edges,
        "False Edges": int(false_edges),
        "False Edge Rate": round(false_edges / n_edges, 4) if n_edges else 0.0,
        "Merged Clusters": int(merged),
        "Attached Outliers": int(attached),
    }


# ---------------------------------------------------------------------------
# Main comparison: Assignment 1 baseline vs. Assignment 2 pipeline
# ---------------------------------------------------------------------------

A1_LABEL = "A1: SIFT + FLANN -> Louvain"
A2_LABEL = "A2: Top-k + ALIKED + LightGlue + MAGSAC -> Louvain"


def compare_assignments(subsets, matcher, candidate_pairs=None, min_inliers=15,
                        baseline_params=None, magsac_threshold=1.0, resolution=1.0,
                        seed=42, baseline_runs=None, outlier_label="outliers",
                        a2_label=A2_LABEL, verbose=True,
                        a2_postprocess=None):
    """Evaluate the Assignment 1 baseline and the Assignment 2 pipeline side by side.

    Both pipelines end with the same weighted Louvain clustering, so the
    comparison isolates the effect of the matching and verification stages.

    Parameters
    ----------
    subsets : dict
        Maps a subset name to a table in the subset schema of ``src.data``.
    matcher : object
        Local matcher of the Assignment 2 pipeline, for example
        ``src.models.LocalFeatureMatcher``.
    candidate_pairs : dict or None
        Maps a subset name to its candidate pairs from global retrieval (a table
        with ``image1`` and ``image2`` columns). A missing entry or ``None``
        means that all pairs are matched.
    min_inliers : int
        Edge threshold of the Assignment 2 adjacency matrix.
    baseline_params : dict or None
        Parameters of ``src.models.run_baseline`` (SIFT method).
    baseline_runs : dict or None
        Precomputed baseline runs keyed by subset name (``run_baseline``
        output), which avoids running the baseline twice.
    a2_label : str
        Name of the Assignment 2 pipeline in the table; useful when the
        fallback matcher or exhaustive pairs are used.
    a2_postprocess : callable or None
        Optional postprocessing applied only to Assignment 2 clusters,
        for example two-stage outlier pruning.

    Returns
    -------
    results : pandas.DataFrame
        One row per subset and pipeline with ARI, pairwise precision, recall
        and F1, the number of clusters, the graph error statistics and the
        runtime in seconds.
    runs : dict
        ``runs[subset]["A1"]`` and ``runs[subset]["A2"]`` hold the raw outputs.
    """
    from src.data import subset_inputs
    from src.models import run_baseline, run_local_matching_pipeline

    baseline_params = {"nfeatures": 1000, "ratio": 0.75, "min_matches": 20,
                       **(baseline_params or {})}
    candidate_pairs = candidate_pairs or {}
    baseline_runs = baseline_runs or {}

    rows, runs = [], {}
    for name, subset_df in subsets.items():
        image_ids, path_lookup, scene_map = subset_inputs(subset_df)

        a1 = baseline_runs.get(name)
        if a1 is None:
            a1 = run_baseline(image_ids, path_lookup, method="SIFT", resolution=resolution,
                              seed=seed, **baseline_params)
        a1_adjacency = _pairs_to_adjacency(a1["pairs"], image_ids,
                                           baseline_params["min_matches"])

        pairs = candidate_pairs.get(name)
        a2 = run_local_matching_pipeline(
            image_ids, path_lookup, matcher, pairs=pairs, min_inliers=min_inliers,
            magsac_threshold=magsac_threshold, resolution=resolution, seed=seed,
            postprocess=a2_postprocess,
        )
        if hasattr(matcher, "clear_cache"):
            matcher.clear_cache()
        runs[name] = {"A1": a1, "A2": a2}

        for label, run, adjacency, runtime, n_pairs in [
            (A1_LABEL, a1, a1_adjacency, a1["runtime_seconds"], len(a1["pairs"])),
            (a2_label, a2, a2["adjacency"], a2["runtime_seconds"]["total"],
             len(a2["verified_pairs"])),
        ]:
            metrics = evaluate_clustering(run["clusters"], image_ids, scene_map,
                                          outlier_label=outlier_label)
            errors = graph_error_statistics(adjacency, image_ids, run["clusters"],
                                            scene_map, outlier_label)
            row = {"Subset": name, "Pipeline": label, "Pairs Matched": n_pairs,
                   "Clusters": len(run["clusters"]), **metrics,
                   "False Edges": errors["False Edges"],
                   "Merged Clusters": errors["Merged Clusters"],
                   "Attached Outliers": errors["Attached Outliers"],
                   "Runtime (s)": round(runtime, 2)}
            rows.append(row)
            if verbose:
                print(f"[{name} | {label.split(':')[0]}] ARI={row['ARI']:.4f} "
                      f"F1={row['Pairwise F1']:.4f} clusters={row['Clusters']} "
                      f"time={row['Runtime (s)']:.2f}s")

    return pd.DataFrame(rows), runs


def _pairs_to_adjacency(pairs_df, image_ids, min_matches):
    """Adjacency matrix of the Assignment 1 graph (good-match counts)."""
    index = {name: i for i, name in enumerate(image_ids)}
    adjacency = np.zeros((len(image_ids), len(image_ids)))
    for image1, image2, value in zip(pairs_df["image1"], pairs_df["image2"],
                                     pairs_df["good_matches"]):
        if value >= min_matches:
            i, j = index[image1], index[image2]
            adjacency[i, j] = adjacency[j, i] = value
    return adjacency


def plot_assignment_comparison(results_df, metrics=("ARI", "Pairwise F1", "Runtime (s)")):
    """Grouped bar charts of the main comparison, one panel per metric."""
    subsets = list(dict.fromkeys(results_df["Subset"]))
    pipelines = list(dict.fromkeys(results_df["Pipeline"]))
    x = np.arange(len(subsets))
    width = 0.8 / len(pipelines)

    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4.5))
    axes = np.atleast_1d(axes)
    for ax, metric in zip(axes, metrics):
        for k, pipeline in enumerate(pipelines):
            values = [
                results_df.loc[(results_df["Subset"] == s) & (results_df["Pipeline"] == pipeline),
                               metric].iloc[0]
                for s in subsets
            ]
            bars = ax.bar(x + (k - (len(pipelines) - 1) / 2) * width, values, width,
                          label=pipeline.split(":")[0])
            ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
        ax.set_xticks(x)
        ax.set_xticklabels(subsets, rotation=15)
        ax.set_title(metric)
        if metric != "Runtime (s)":
            ax.set_ylim(0, 1.1)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(loc="lower left")
    fig.suptitle("Assignment 1 baseline vs. Assignment 2 pipeline")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Ablation: min_inliers threshold
# ---------------------------------------------------------------------------

def min_inliers_ablation(verified_pairs_by_subset, subsets, thresholds=(15, 25, 40),
                         resolution=1.0, seed=42, outlier_label="outliers"):
    """Study the effect of the ``min_inliers`` edge threshold.

    The expensive matching and verification steps do not depend on the
    threshold, so the verified pair statistics are computed once and only the
    adjacency matrix and the clustering are rebuilt for every threshold.

    Parameters
    ----------
    verified_pairs_by_subset : dict
        Maps a subset name to its ``verify_pairs`` table.
    subsets : dict
        Maps a subset name to a table in the subset schema.
    thresholds : sequence of int
        Values of ``min_inliers`` to evaluate.

    Returns
    -------
    pandas.DataFrame
        One row per subset and threshold with the number of edges, false
        cross-scene edges, merged clusters, attached outliers, cluster count,
        ARI and pairwise F1.
    """
    from src.data import subset_inputs
    from src.models import build_weighted_adjacency, cluster_from_adjacency

    rows = []
    for name, verified in verified_pairs_by_subset.items():
        image_ids, _, scene_map = subset_inputs(subsets[name])
        n_scenes = len({s for s in scene_map.values() if s != outlier_label})
        for threshold in thresholds:
            adjacency = build_weighted_adjacency(image_ids, verified, min_inliers=threshold)
            _, clusters = cluster_from_adjacency(adjacency, image_ids, resolution, seed)
            metrics = evaluate_clustering(clusters, image_ids, scene_map, outlier_label)
            errors = graph_error_statistics(adjacency, image_ids, clusters, scene_map,
                                            outlier_label)
            rows.append({
                "Subset": name,
                "min_inliers": threshold,
                "Scenes": n_scenes,
                "Clusters": len(clusters),
                **errors,
                "ARI": metrics["ARI"],
                "Pairwise F1": metrics["Pairwise F1"],
            })
    return pd.DataFrame(rows)


def plot_min_inliers_ablation(ablation_df,
                              metrics=("False Edges", "Clusters", "ARI", "Pairwise F1")):
    """Line plots of the ``min_inliers`` ablation, one panel per metric."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4))
    axes = np.atleast_1d(axes)
    for ax, metric in zip(axes, metrics):
        for name, group in ablation_df.groupby("Subset", sort=False):
            ax.plot(group["min_inliers"], group[metric], marker="o", label=name)
        if metric == "Clusters":
            for name, group in ablation_df.groupby("Subset", sort=False):
                ax.axhline(group["Scenes"].iloc[0], linestyle=":", linewidth=0.8, color="gray")
        ax.set_xlabel("min_inliers")
        ax.set_title(metric)
        ax.set_xticks(sorted(ablation_df["min_inliers"].unique()))
        if metric in ("ARI", "Pairwise F1"):
            ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Effect of the min_inliers edge threshold (dotted: true number of scenes)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Summaries and plots used in the Assignment 2 notebook
# ---------------------------------------------------------------------------

def inlier_statistics_by_pair_type(verified_pairs, scene_map, outlier_label="outliers"):
    """Median match statistics of same-scene and different-scene pairs.

    A large gap between the two groups indicates that the verified inlier
    count separates scenes reliably.
    """
    pairs = verified_pairs.copy()
    same = [
        _is_same_scene(scene_map[a], scene_map[b], outlier_label)
        for a, b in zip(pairs["image1"], pairs["image2"])
    ]
    pairs["Pair type"] = np.where(same, "same scene", "different scenes")
    summary = pairs.groupby("Pair type")[["num_matches", "num_inliers", "inlier_ratio"]].median()
    summary["Pairs"] = pairs.groupby("Pair type").size()
    return summary.round(3)


def plot_baseline_results(results_df, metrics=("ARI", "Pairwise F1")):
    """Grouped bar charts of the baseline evaluation (one bar per method)."""
    subsets = list(dict.fromkeys(results_df["Subset"]))
    methods = list(dict.fromkeys(results_df["Method"]))
    x = np.arange(len(subsets))
    width = 0.8 / len(methods)

    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 4.5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, metric in zip(axes, metrics):
        for k, method in enumerate(methods):
            values = [
                results_df.loc[(results_df["Subset"] == s) & (results_df["Method"] == method),
                               metric].iloc[0]
                for s in subsets
            ]
            ax.bar(x + (k - (len(methods) - 1) / 2) * width, values, width, label=method)
        ax.set_xticks(x)
        ax.set_xticklabels(subsets)
        ax.set_title(f"Baseline {metric} per validation subset")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Score")
    axes[0].legend()
    fig.tight_layout()
    return fig
