"""Models: local features, matching, geometric verification, and graph clustering.

Assignment 1 baseline
    SIFT/ORB features -> ratio-test matching -> weighted graph -> Louvain.

Assignment 2 local-matching stage
    Candidate pairs -> ALIKED + LightGlue matching -> MAGSAC++ verification of
    the fundamental matrix -> weighted adjacency matrix of verified inliers ->
    the same weighted Louvain clustering as the baseline.

Candidate pairs may come from a global-retrieval module (any table with the
columns ``image1`` and ``image2``); when none are given, all pairs are matched.
Optional image resizing is supplied as a function so that the preprocessing
module can be plugged in without changes here.
"""

import os
import time
from itertools import combinations

import cv2
import networkx as nx
import numpy as np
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


# ---------------------------------------------------------------------------
# Assignment 2: candidate pairs
# ---------------------------------------------------------------------------

def candidate_pairs(image_ids, pairs=None):
    """Return the image pairs to be matched as a list of ``(image1, image2)`` tuples.

    Parameters
    ----------
    image_ids : sequence of str
        Images of the subset.
    pairs : pandas.DataFrame or sequence of tuple or None
        Candidate pairs, for example the top-k pairs of a global-retrieval
        module (a table with ``image1`` and ``image2`` columns). ``None`` means
        exhaustive matching of all ``N (N - 1) / 2`` pairs.

    Pairs that reference unknown images are rejected, and duplicated or
    reversed pairs are kept only once.
    """
    image_ids = list(image_ids)
    if pairs is None:
        return list(combinations(image_ids, 2))

    if isinstance(pairs, pd.DataFrame):
        pairs = list(zip(pairs["image1"], pairs["image2"]))

    known = set(image_ids)
    order = {image_id: index for index, image_id in enumerate(image_ids)}
    unique = []
    seen = set()
    for image1, image2 in pairs:
        if image1 not in known or image2 not in known:
            raise ValueError(f"Candidate pair ({image1}, {image2}) contains an unknown image.")
        if image1 == image2:
            continue
        key = tuple(sorted((image1, image2), key=order.get))
        if key not in seen:
            seen.add(key)
            unique.append(key)
    return unique


# ---------------------------------------------------------------------------
# Assignment 2: ALIKED + LightGlue local matching
# ---------------------------------------------------------------------------

class LocalFeatureMatcher:
    """Extract local features and match candidate image pairs.

    Two backends are available:

    - ``"aliked_lightglue"``: ALIKED keypoints and descriptors with the
      LightGlue matcher from ``kornia`` (pretrained weights; intended for a
      Colab GPU).
    - ``"sift_cpu"``: OpenCV SIFT with mutual nearest-neighbour ratio-test
      matching. It needs no model weights and runs on any CPU, so it serves as
      a lightweight fallback for local smoke tests.

    Features are computed once per image and cached, so an image that occurs
    in many candidate pairs is processed only once.

    Parameters
    ----------
    backend : {"aliked_lightglue", "sift_cpu"}
        Matching backend.
    device : str or None
        Torch device for ``"aliked_lightglue"``; CUDA is used when available.
    max_num_keypoints : int
        Maximum number of keypoints per image.
    detection_threshold : float
        ALIKED keypoint score threshold.
    match_threshold : float
        LightGlue confidence threshold (``filter_threshold``).
    ratio : float
        Lowe's ratio for the ``"sift_cpu"`` backend.
    resize_fn : callable or None
        Optional ``resize_fn(image) -> (resized_image, scale)`` with
        ``scale = [scale_x, scale_y]``, supplied by the preprocessing module.
        Keypoints are always returned in original image coordinates.
    extractor, lightglue : torch.nn.Module or None
        Pre-built models. When given, no weights are downloaded; this is used
        for offline tests with randomly initialised networks.
    """

    BACKENDS = ("aliked_lightglue", "sift_cpu")

    def __init__(self, backend="aliked_lightglue", device=None, max_num_keypoints=2048,
                 detection_threshold=0.2, match_threshold=0.1, ratio=0.8,
                 resize_fn=None, extractor=None, lightglue=None):
        if backend not in self.BACKENDS:
            raise ValueError(f"backend must be one of {self.BACKENDS}, got '{backend}'.")
        self.backend = backend
        self.max_num_keypoints = max_num_keypoints
        self.ratio = ratio
        self.resize_fn = resize_fn
        self._cache = {}

        if backend == "aliked_lightglue":
            import kornia.feature as KF
            import torch

            self.device = torch.device(
                device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
            )
            if extractor is None:
                extractor = KF.ALIKED.from_pretrained(
                    "aliked-n16", max_num_keypoints=max_num_keypoints,
                    detection_threshold=detection_threshold, device=self.device,
                )
            if lightglue is None:
                lightglue = KF.LightGlue("aliked", filter_threshold=match_threshold)
            self.extractor = extractor.to(self.device).eval()
            self.lightglue = lightglue.to(self.device).eval()
        else:
            self.device = None
            self.sift = cv2.SIFT_create(nfeatures=max_num_keypoints)

    # -- feature extraction --------------------------------------------------

    def _load(self, image_path, grayscale):
        flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
        image = cv2.imread(image_path, flag)
        if image is None:
            raise FileNotFoundError(f"Image not found or unreadable: {image_path}")
        if not grayscale:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        scale = np.ones(2)
        if self.resize_fn is not None:
            image, scale = self.resize_fn(image)
            scale = np.asarray(scale, dtype=np.float64)
        return image, scale

    def extract(self, image_path):
        """Return cached features of one image.

        The result is a dictionary with ``keypoints`` (``(K, 2)`` array in
        original image coordinates), ``descriptors`` and ``image_size``
        (``(width, height)`` of the image the network actually processed).
        """
        if image_path in self._cache:
            return self._cache[image_path]

        if self.backend == "aliked_lightglue":
            import torch

            image, scale = self._load(image_path, grayscale=False)
            tensor = torch.from_numpy(image).permute(2, 0, 1).float().div(255.0)
            with torch.inference_mode():
                features = self.extractor(tensor.unsqueeze(0).to(self.device))[0]
            keypoints = features.keypoints
            if self.max_num_keypoints and keypoints.shape[0] > self.max_num_keypoints:
                top = torch.topk(features.keypoint_scores, self.max_num_keypoints).indices
                keypoints, descriptors = keypoints[top], features.descriptors[top]
            else:
                descriptors = features.descriptors
            record = {
                "keypoints_net": keypoints,          # network coordinates, on device
                "descriptors": descriptors,          # on device
                "keypoints": keypoints.float().cpu().numpy() / scale,
                "image_size": (image.shape[1], image.shape[0]),
            }
        else:
            image, scale = self._load(image_path, grayscale=True)
            cv_keypoints, descriptors = self.sift.detectAndCompute(image, None)
            points = np.array([kp.pt for kp in cv_keypoints], dtype=np.float64).reshape(-1, 2)
            record = {
                "keypoints": points / scale,
                "descriptors": descriptors,
                "image_size": (image.shape[1], image.shape[0]),
            }

        self._cache[image_path] = record
        return record

    # -- matching ------------------------------------------------------------

    def _match_indices(self, features1, features2):
        """Return an ``(M, 2)`` array of matched keypoint indices."""
        if len(features1["keypoints"]) == 0 or len(features2["keypoints"]) == 0:
            return np.empty((0, 2), dtype=np.int64)

        if self.backend == "aliked_lightglue":
            import torch

            def as_input(features):
                return {
                    "keypoints": features["keypoints_net"][None],
                    "descriptors": features["descriptors"][None],
                    "image_size": torch.tensor([features["image_size"]], device=self.device),
                }

            with torch.inference_mode():
                output = self.lightglue({"image0": as_input(features1),
                                         "image1": as_input(features2)})
            return output["matches"][0].cpu().numpy().astype(np.int64).reshape(-1, 2)

        descriptors1, descriptors2 = features1["descriptors"], features2["descriptors"]
        if descriptors1 is None or descriptors2 is None or len(descriptors2) < 2 or len(descriptors1) < 2:
            return np.empty((0, 2), dtype=np.int64)
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        forward = {
            pair[0].queryIdx: pair[0].trainIdx
            for pair in matcher.knnMatch(descriptors1, descriptors2, k=2)
            if len(pair) == 2 and pair[0].distance < self.ratio * pair[1].distance
        }
        backward = {
            pair[0].queryIdx: pair[0].trainIdx
            for pair in matcher.knnMatch(descriptors2, descriptors1, k=2)
            if len(pair) == 2 and pair[0].distance < self.ratio * pair[1].distance
        }
        mutual = [(i, j) for i, j in forward.items() if backward.get(j) == i]
        return np.array(mutual, dtype=np.int64).reshape(-1, 2)

    def match(self, image_path1, image_path2):
        """Match two images.

        Returns
        -------
        numpy.ndarray
            ``(M, 4)`` array of correspondences ``[x1, y1, x2, y2]`` in original
            image coordinates.
        """
        features1 = self.extract(image_path1)
        features2 = self.extract(image_path2)
        indices = self._match_indices(features1, features2)
        if len(indices) == 0:
            return np.empty((0, 4), dtype=np.float64)
        return np.hstack([features1["keypoints"][indices[:, 0]],
                          features2["keypoints"][indices[:, 1]]]).astype(np.float64)


    #  matching keypoint indices for SfM ------------------------------------------------------

    def match_indices(self, image_path1, image_path2):
        """Return matched keypoint indices for SfM integration.

        Returns
        -------
        numpy.ndarray
            (M, 2) array of matched keypoint indices.
        """

        features1 = self.extract(image_path1)
        features2 = self.extract(image_path2)

        indices = self._match_indices(
            features1,
            features2
        )

        return indices.astype(np.int64)
    #--------------------------------------------------------------
    

    def clear_cache(self):
        """Release cached features, for example between validation subsets."""
        self._cache.clear()


def match_candidate_pairs(image_ids, path_lookup, matcher, pairs=None, verbose=False):
    """Match every candidate pair of a subset.

    Parameters
    ----------
    image_ids : sequence of str
        Images of the subset.
    path_lookup : dict
        Maps an image identifier to its file path.
    matcher : LocalFeatureMatcher
        Any object with a ``match(path1, path2) -> (M, 4) array`` method.
    pairs : pandas.DataFrame, sequence of tuple, or None
        Candidate pairs (see :func:`candidate_pairs`); ``None`` matches all pairs.

    Returns
    -------
    dict
        Maps ``(image1, image2)`` to its ``(M, 4)`` correspondence array.
    """
    selected = candidate_pairs(image_ids, pairs)
    results = {}
    for index, (image1, image2) in enumerate(selected, start=1):
        results[(image1, image2)] = matcher.match(path_lookup[image1], path_lookup[image2])
        if verbose and index % 100 == 0:
            print(f"Matched {index}/{len(selected)} pairs")
    return results


# ---------------------------------------------------------------------------
# Assignment 2: MAGSAC++ geometric verification
# ---------------------------------------------------------------------------

MIN_POINTS_FUNDAMENTAL = 8


def verify_matches_magsac(matches, threshold=1.0, confidence=0.999, max_iters=10000):
    """Verify correspondences with a MAGSAC++ estimate of the fundamental matrix.

    Two views of the same rigid scene satisfy the epipolar constraint
    ``x2^T F x1 = 0``. MAGSAC++ estimates ``F`` robustly and marks the
    correspondences that are consistent with it as inliers; accidental
    matches between different scenes rarely agree on one epipolar geometry.

    Parameters
    ----------
    matches : numpy.ndarray
        ``(M, 4)`` correspondences ``[x1, y1, x2, y2]``.
    threshold : float
        Maximum epipolar distance, in pixels, for an inlier.
    confidence : float
        Desired probability that the estimate is correct.
    max_iters : int
        Maximum number of iterations.

    Returns
    -------
    inlier_mask : numpy.ndarray of bool
        One entry per correspondence.
    fundamental : numpy.ndarray or None
        The estimated ``3 x 3`` matrix, or ``None`` when estimation failed or
        fewer than eight correspondences were available.
    """
    matches = np.asarray(matches, dtype=np.float64).reshape(-1, 4)
    mask = np.zeros(len(matches), dtype=bool)
    if len(matches) < MIN_POINTS_FUNDAMENTAL:
        return mask, None

    fundamental, inliers = cv2.findFundamentalMat(
        matches[:, :2], matches[:, 2:], cv2.USAC_MAGSAC, threshold, confidence, max_iters
    )
    if fundamental is None or inliers is None or fundamental.shape != (3, 3):
        return mask, None
    return inliers.ravel().astype(bool), fundamental


def verify_pairs(match_results, threshold=1.0, confidence=0.999, max_iters=10000):
    """Run MAGSAC++ verification on all matched pairs.

    Returns
    -------
    pandas.DataFrame
        Columns ``image1``, ``image2``, ``num_matches``, ``num_inliers`` and
        ``inlier_ratio``, one row per pair.
    """
    rows = []
    for (image1, image2), matches in match_results.items():
        mask, _ = verify_matches_magsac(matches, threshold, confidence, max_iters)
        num_matches, num_inliers = len(matches), int(mask.sum())
        rows.append({
            "image1": image1,
            "image2": image2,
            "num_matches": num_matches,
            "num_inliers": num_inliers,
            "inlier_ratio": num_inliers / num_matches if num_matches else 0.0,
        })
    columns = ["image1", "image2", "num_matches", "num_inliers", "inlier_ratio"]
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------
# Assignment 2: weighted adjacency matrix and clustering
# ---------------------------------------------------------------------------

def build_weighted_adjacency(image_ids, verified_pairs, min_inliers=15, weight="num_inliers"):
    """Convert verified pair statistics into a weighted adjacency matrix.

    Entry ``A[i, j]`` is the number of verified inliers between images ``i``
    and ``j`` when it reaches ``min_inliers`` and ``0`` otherwise. The matrix is
    symmetric with a zero diagonal, and its row and column order follows
    ``image_ids``. Pairs that were never matched (for example pairs removed
    by global retrieval) also receive ``0``.

    Parameters
    ----------
    image_ids : sequence of str
        Images of the subset, in the desired matrix order.
    verified_pairs : pandas.DataFrame
        Output of :func:`verify_pairs`.
    min_inliers : int
        Minimum number of inliers for an edge.
    weight : str
        Column used as the edge weight.

    Returns
    -------
    numpy.ndarray
        ``(N, N)`` float matrix.
    """
    image_ids = list(image_ids)
    index = {image_id: i for i, image_id in enumerate(image_ids)}
    adjacency = np.zeros((len(image_ids), len(image_ids)), dtype=np.float64)
    for image1, image2, value in zip(verified_pairs["image1"], verified_pairs["image2"],
                                     verified_pairs[weight]):
        if value >= min_inliers and value > 0:
            i, j = index[image1], index[image2]
            adjacency[i, j] = adjacency[j, i] = float(value)
    return adjacency


def adjacency_to_pairs(adjacency, image_ids):
    """Convert an adjacency matrix to the pair table used by :func:`cluster_images`.

    Only non-zero entries are listed; the weight is stored in the
    ``good_matches`` column that the Assignment 1 clustering reads.
    """
    adjacency = np.asarray(adjacency)
    rows, cols = np.nonzero(np.triu(adjacency, k=1))
    return pd.DataFrame({
        "image1": [image_ids[i] for i in rows],
        "image2": [image_ids[j] for j in cols],
        "good_matches": adjacency[rows, cols],
    }, columns=["image1", "image2", "good_matches"])


def cluster_from_adjacency(adjacency, image_ids, resolution=1.0, seed=42):
    """Run the weighted Louvain clustering of Assignment 1 on an adjacency matrix.

    Thresholding is already contained in the matrix, so every non-zero entry
    becomes an edge. Returns ``(graph, clusters)`` like :func:`cluster_images`.
    """
    pairs = adjacency_to_pairs(adjacency, list(image_ids))
    return cluster_images(list(image_ids), pairs, min_matches=0,
                          resolution=resolution, seed=seed)


def run_local_matching_pipeline(image_ids, path_lookup, matcher, pairs=None, min_inliers=15,
                                magsac_threshold=1.0, resolution=1.0, seed=42,
                                postprocess=None, verbose=False):
    """Run the complete local-matching stage on one validation subset.

    Candidate pairs -> local matching -> MAGSAC++ verification -> weighted
    adjacency matrix -> weighted Louvain clustering.

    Parameters
    ----------
    postprocess : callable or None
        Optional ``postprocess(graph, clusters) -> clusters`` hook, for example
        an outlier filter supplied by another module.

    Returns
    -------
    dict
        ``verified_pairs``, ``adjacency``, ``graph``, ``clusters`` and the
        runtime of the matching, verification and clustering steps in seconds.
    """
    start = time.perf_counter()
    match_results = match_candidate_pairs(image_ids, path_lookup, matcher, pairs, verbose)
    matched = time.perf_counter()
    verified = verify_pairs(match_results, threshold=magsac_threshold)
    verified_time = time.perf_counter()
    adjacency = build_weighted_adjacency(image_ids, verified, min_inliers=min_inliers)
    graph, clusters = cluster_from_adjacency(adjacency, image_ids, resolution, seed)
    if postprocess is not None:
        clusters = postprocess(graph, clusters)
    end = time.perf_counter()

    return {
        "verified_pairs": verified,
        "adjacency": adjacency,
        "graph": graph,
        "clusters": clusters,
        "runtime_seconds": {
            "matching": matched - start,
            "verification": verified_time - matched,
            "clustering": end - verified_time,
            "total": end - start,
        },
    }
