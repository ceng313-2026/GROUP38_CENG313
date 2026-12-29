"""Building and checking the Kaggle submission file (Image Matching Challenge 2025).

The competition is scored on a hidden test set inside a Kaggle notebook, so
these functions only need the test images and ``sample_submission.csv``. For
every test dataset the final Assignment 2 pipeline is run:

DINOv2 top-k pairs -> ALIKED + LightGlue -> MAGSAC++ -> weighted Louvain ->
two-stage outlier pruning -> PyCOLMAP reconstruction of every cluster.

Single-image clusters are written as ``outliers``. Images that belong to a
cluster but are not registered by SfM keep the cluster label with ``nan`` poses.
"""

import os
import shutil
import subprocess
import tempfile
import zipfile
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from .data import COMPETITION

SUBMISSION_COLUMNS = [
    "image_id", "dataset", "scene", "image", "rotation_matrix", "translation_vector",
]
OUTLIER_SCENE = "outliers"
NAN_ROTATION = ";".join(["nan"] * 9)
NAN_TRANSLATION = ";".join(["nan"] * 3)


def format_pose(rotation, translation):
    """Write a 3x3 rotation (row-major) and a 3-vector as ';'-separated strings."""
    rotation = np.asarray(rotation, dtype=float).reshape(9)
    translation = np.asarray(translation, dtype=float).reshape(3)
    return (";".join(f"{v:.9f}" for v in rotation),
            ";".join(f"{v:.9f}" for v in translation))


def reconstruct_cluster(image_ids, path_lookup, matcher, pairs, work_dir):
    """Run PyCOLMAP on one cluster and return ``{image_id: (R, t)}``.

    Same steps as Section 11 of the notebook: custom keypoints and matches are
    written to a COLMAP database, verified, and passed to incremental mapping.
    The largest model is used. Returns an empty dict if nothing is registered.
    """
    from .sfm import (
        create_sfm_database,
        prepare_sfm_data,
        run_sfm_reconstruction,
        verify_sfm_matches,
    )

    work_dir = Path(work_dir)
    sfm_data = prepare_sfm_data(image_ids, path_lookup, matcher, pairs=pairs)
    if sum(len(m) for m in sfm_data["matches"].values()) == 0:
        return {}

    database = create_sfm_database(sfm_data, path_lookup, work_dir / "database.db")
    if verify_sfm_matches(database["database_path"])["inlier_matches"] == 0:
        return {}

    models = run_sfm_reconstruction(database, work_dir / "reconstruction")
    if not models:
        return {}

    best = max(models.values(), key=lambda m: (m.num_reg_images(), m.num_points3D()))
    poses = {}
    for image_id, colmap_id in database["image_id_mapping"].items():
        if colmap_id not in best.images or not best.images[colmap_id].has_pose:
            continue
        pose = best.images[colmap_id].cam_from_world()
        poses[image_id] = (np.asarray(pose.rotation.matrix()), np.asarray(pose.translation))
    return poses


def predict_dataset(image_ids, path_lookup, dinov2_model, matcher, top_k=10,
                    min_inliers=15, verbose=False):
    """Cluster and pose the images of one test dataset.

    Returns ``{image_id: (scene_label, rotation_string, translation_string)}``.
    """
    from .models import run_local_matching_pipeline
    from .outliers import prune_outliers_two_stage
    from .retrieval import (
        compute_cosine_similarity,
        extract_dinov2_embeddings,
        generate_topk_candidate_pairs,
    )

    image_ids = list(image_ids)
    predictions = {i: (OUTLIER_SCENE, NAN_ROTATION, NAN_TRANSLATION) for i in image_ids}
    if len(image_ids) < 2:
        return predictions

    embeddings = extract_dinov2_embeddings(image_ids, path_lookup, dinov2_model)
    pairs = generate_topk_candidate_pairs(
        image_ids, compute_cosine_similarity(embeddings), k=top_k
    )
    run = run_local_matching_pipeline(
        image_ids, path_lookup, matcher, pairs=pairs, min_inliers=min_inliers,
        postprocess=partial(prune_outliers_two_stage, min_inliers=min_inliers),
        verbose=verbose,
    )
    verified = run["verified_pairs"]

    clusters = sorted((sorted(c) for c in run["clusters"] if len(c) > 1),
                      key=len, reverse=True)
    for number, cluster in enumerate(clusters, start=1):
        label = f"cluster{number}"
        for image_id in cluster:
            predictions[image_id] = (label, NAN_ROTATION, NAN_TRANSLATION)

        members = set(cluster)
        cluster_pairs = verified[
            verified["image1"].isin(members) & verified["image2"].isin(members)
        ][["image1", "image2"]]
        if cluster_pairs.empty:
            continue

        work_dir = tempfile.mkdtemp(prefix=f"sfm_{label}_")
        try:
            poses = reconstruct_cluster(cluster, path_lookup, matcher, cluster_pairs, work_dir)
        except (ValueError, RuntimeError) as error:
            if verbose:
                print(f"  {label}: reconstruction failed ({error})")
            poses = {}
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

        for image_id, (rotation, translation) in poses.items():
            predictions[image_id] = (label, *format_pose(rotation, translation))
        if verbose:
            print(f"  {label}: {len(cluster)} images, {len(poses)} registered")

    matcher.clear_cache()
    return predictions


def build_submission(sample_df, image_root, dinov2_model, matcher, datasets=None,
                     top_k=10, min_inliers=15, verbose=True):
    """Predict every row of ``sample_submission.csv`` and return the submission table.

    ``image_root`` contains one folder per dataset. ``datasets`` restricts the
    run to some datasets (used for a short check in Colab); by default all are
    processed. A dataset that fails is written as outliers, so that a valid
    file is always produced.
    """
    sample_df = sample_df.copy()
    if datasets is not None:
        sample_df = sample_df[sample_df["dataset"].isin(datasets)]

    rows = []
    for dataset, group in sample_df.groupby("dataset", sort=False):
        keys = [f"{dataset}/{image}" for image in group["image"]]
        path_lookup = {
            key: os.path.join(image_root, dataset, image)
            for key, image in zip(keys, group["image"])
        }
        if verbose:
            print(f"{dataset}: {len(keys)} images")
        try:
            predictions = predict_dataset(keys, path_lookup, dinov2_model, matcher,
                                          top_k=top_k, min_inliers=min_inliers,
                                          verbose=verbose)
        except Exception as error:  # keep the submission valid if one dataset fails
            print(f"{dataset}: pipeline failed ({error}); all images written as outliers")
            predictions = {k: (OUTLIER_SCENE, NAN_ROTATION, NAN_TRANSLATION) for k in keys}

        for (_, row), key in zip(group.iterrows(), keys):
            scene, rotation, translation = predictions[key]
            rows.append({
                "image_id": row["image_id"],
                "dataset": dataset,
                "scene": scene,
                "image": row["image"],
                "rotation_matrix": rotation,
                "translation_vector": translation,
            })

    submission = pd.DataFrame(rows, columns=SUBMISSION_COLUMNS)
    order = {image_id: i for i, image_id in enumerate(sample_df["image_id"])}
    return submission.sort_values("image_id", key=lambda s: s.map(order)).reset_index(drop=True)


def check_submission(submission_df, sample_df):
    """Check the submission against the sample file and return a short summary.

    Raises ``ValueError`` if a column, an image or a pose string is wrong.
    """
    if list(submission_df.columns) != SUBMISSION_COLUMNS:
        raise ValueError(f"Columns must be {SUBMISSION_COLUMNS}.")
    if submission_df["image_id"].duplicated().any():
        raise ValueError("Duplicate image_id values.")
    missing = set(sample_df["image_id"]) - set(submission_df["image_id"])
    extra = set(submission_df["image_id"]) - set(sample_df["image_id"])
    if missing or extra:
        raise ValueError(f"{len(missing)} image_id values missing, {len(extra)} unknown.")

    for column, length in (("rotation_matrix", 9), ("translation_vector", 3)):
        for value in submission_df[column]:
            parts = str(value).split(";")
            if len(parts) != length:
                raise ValueError(f"{column} must have {length} values: {value}")
            [float(p) for p in parts]

    outliers = submission_df["scene"] == OUTLIER_SCENE
    if (submission_df.loc[outliers, "rotation_matrix"] != NAN_ROTATION).any():
        raise ValueError("Outlier images must have nan poses.")

    posed = submission_df["rotation_matrix"] != NAN_ROTATION
    clusters = submission_df.loc[~outliers, ["dataset", "scene"]].drop_duplicates()
    return {
        "rows": len(submission_df),
        "datasets": submission_df["dataset"].nunique(),
        "clusters": len(clusters),
        "outliers": int(outliers.sum()),
        "posed images": int(posed.sum()),
    }


def download_test_images(sample_df, image_root, datasets):
    """Download the public test images of some datasets with the Kaggle API (Colab only)."""
    for dataset in datasets:
        folder = os.path.join(image_root, dataset)
        os.makedirs(folder, exist_ok=True)
        for image in sample_df.loc[sample_df["dataset"] == dataset, "image"]:
            target = os.path.join(folder, image)
            if os.path.isfile(target):
                continue
            subprocess.run([
                "kaggle", "competitions", "download", "-c", COMPETITION,
                "-f", f"test/{dataset}/{image}", "-p", folder, "-q",
            ], check=True)
            zip_path = target + ".zip"
            if os.path.exists(zip_path):
                with zipfile.ZipFile(zip_path) as archive:
                    archive.extractall(folder)
                os.remove(zip_path)
            nested = os.path.join(folder, "test", dataset, image)
            if not os.path.isfile(target) and os.path.isfile(nested):
                shutil.move(nested, target)
