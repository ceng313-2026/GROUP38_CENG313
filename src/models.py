"""Baseline models: feature extraction, matching, and graph clustering."""

import os
import time
from itertools import combinations

import cv2
import networkx as nx
import pandas as pd


def _extract_features(detector, image_names, image_folder=None, path_lookup=None):
    """Run ``detector`` on every image.

    Image files are located either as ``image_folder/<name>`` or, for subsets
    that mix several datasets, through ``path_lookup[name]``.
    """
    features = {}
    for name in image_names:
        if path_lookup is not None:
            image_path = path_lookup[name]
        else:
            image_path = os.path.join(image_folder, name)
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        keypoints, descriptors = detector.detectAndCompute(image, None)
        features[name] = {"keypoints": keypoints, "descriptors": descriptors}
    return features


def extract_sift_features(image_names, image_folder=None, nfeatures=1000, path_lookup=None):
    """Extract SIFT keypoints and descriptors from grayscale images."""
    return _extract_features(cv2.SIFT_create(nfeatures=nfeatures), image_names,
                             image_folder, path_lookup)


def extract_orb_features(image_names, image_folder=None, nfeatures=1000, path_lookup=None):
    """Extract ORB keypoints and binary descriptors from grayscale images."""
    return _extract_features(cv2.ORB_create(nfeatures=nfeatures), image_names,
                             image_folder, path_lookup)


def _match_all_pairs(matcher, image_names, features, ratio):
    rows = []
    for name1, name2 in combinations(image_names, 2):
        des1 = features[name1]["descriptors"]
        des2 = features[name2]["descriptors"]
        good = 0
        if des1 is not None and des2 is not None and len(des2) >= 2:
            for pair in matcher.knnMatch(des1, des2, k=2):
                if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                    good += 1  # Lowe's ratio test
        rows.append({"image1": name1, "image2": name2, "good_matches": good})
    return pd.DataFrame(rows)


def match_sift_features(image_names, features, ratio=0.75):
    """Match all SIFT descriptor pairs with FLANN and Lowe's ratio test."""
    cv2.setRNGSeed(42)
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    return _match_all_pairs(flann, image_names, features, ratio)


def match_orb_features(image_names, features, ratio=0.75):
    """Match all ORB descriptor pairs with BFMatcher (Hamming distance)."""
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    return _match_all_pairs(bf, image_names, features, ratio)


def cluster_images(image_names, pairs_df, min_matches=20, resolution=1.0, seed=42):
    """Build a weighted match graph and run weighted Louvain clustering.

    Every image is a node; an edge links two images with at least
    ``min_matches`` good matches, weighted by the match count.
    Returns ``(graph, clusters)``.
    """
    graph = nx.Graph()
    graph.add_nodes_from(image_names)
    for _, row in pairs_df.iterrows():
        if row["good_matches"] >= min_matches:
            graph.add_edge(
                row["image1"], row["image2"],
                weight=float(row["good_matches"])
            )
    clusters = nx.community.louvain_communities(
        graph, weight="weight", resolution=resolution, seed=seed
    )
    return graph, clusters


# ---------------------------------------------------------------------------
# End-to-end baseline pipeline
# ---------------------------------------------------------------------------

BASELINE_METHODS = {
    "SIFT": (extract_sift_features, match_sift_features),
    "ORB": (extract_orb_features, match_orb_features),
}


def run_baseline(image_ids, path_lookup, method="SIFT", nfeatures=1000, ratio=0.75,
                 min_matches=20, resolution=1.0, seed=42, postprocess=None):
    """Run the feature-matching baseline on one validation subset.

    Pipeline: local features (SIFT or ORB) -> ratio-test matching of all image
    pairs -> weighted match graph -> weighted Louvain communities.

    Parameters
    ----------
    image_ids : list of str
        Identifiers of the subset images.
    path_lookup : dict
        Maps every identifier to its image file.
    method : {"SIFT", "ORB"}
        Feature extractor and matcher pair.
    nfeatures, ratio, min_matches, resolution, seed
        Parameters of the Assignment 1 baseline.
    postprocess : callable or None
        Optional ``postprocess(graph, clusters) -> clusters`` hook applied after
        clustering, for example an outlier filter supplied by another module.

    Returns
    -------
    dict
        ``graph``, ``clusters``, ``pairs`` (match counts of all pairs) and
        ``runtime_seconds``.
    """
    if method not in BASELINE_METHODS:
        raise ValueError(f"Unknown method '{method}'. Choose from {list(BASELINE_METHODS)}.")
    extract, match = BASELINE_METHODS[method]

    start = time.perf_counter()
    features = extract(image_ids, nfeatures=nfeatures, path_lookup=path_lookup)
    pairs = match(image_ids, features, ratio=ratio)
    graph, clusters = cluster_images(
        image_ids, pairs, min_matches=min_matches, resolution=resolution, seed=seed
    )
    if postprocess is not None:
        clusters = postprocess(graph, clusters)
    runtime = time.perf_counter() - start

    return {"graph": graph, "clusters": clusters, "pairs": pairs, "runtime_seconds": runtime}
