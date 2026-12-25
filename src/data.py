"""Data loading, downloading, dataset-selection, subset-loading, and camera-pose helpers.

Validation subsets share one table format (the *subset schema*), so the
baseline evaluation treats single-dataset subsets such as ``stairs`` and
mixed subsets such as ``noisy_subset`` in exactly the same way:

=============  ==========================================================
Column         Meaning
=============  ==========================================================
``dataset``    Competition dataset the image comes from.
``scene``      Ground-truth scene label (``"outliers"`` for outliers).
``image``      Image file name inside ``<image_root>/<dataset>/``.
``image_id``   ``"<dataset>/<image>"``; unique across datasets.
``scene_id``   ``"<dataset>/<scene>"``, or ``"outliers"`` for outliers.
``image_path`` Path of the image file.
=============  ==========================================================

The ``noisy_subset`` itself is created by a separate module; this module only
loads its split file through :func:`load_subset_split`.
"""

import os
import shutil
import subprocess
import zipfile

import numpy as np
import pandas as pd

import cv2

COMPETITION = "image-matching-challenge-2025"

# Label the competition uses for images that belong to no scene.
OUTLIER_LABEL = "outliers"

# Columns every subset split file must provide.
REQUIRED_SUBSET_COLUMNS = ("dataset", "scene", "image")


def load_labels(labels_path):
    """Load the ground-truth training labels CSV."""
    return pd.read_csv(labels_path)


def select_datasets(df, dataset_names):
    """Return the rows of the labels table that belong to the given datasets."""
    return df[df["dataset"].isin(dataset_names)].copy()


def get_image_names(dataset_df):
    """Return image filenames from a dataset subset."""
    return dataset_df["image"].tolist()


def summarize_datasets(df):
    """Number of images and ground-truth scenes per dataset."""
    return df.groupby("dataset").agg(
        image_count=("image", "count"),
        scene_count=("scene", "nunique"),
    ).reset_index()


def build_scene_map(df):
    """Map each image name to its ground-truth scene label."""
    return dict(zip(df["image"], df["scene"]))


def valid_pose_format(value, expected_length):
    """Check whether a semicolon-separated pose value has valid numeric entries."""
    if pd.isna(value):
        return False

    try:
        values = np.array([float(x) for x in str(value).split(";")])
        return len(values) == expected_length and np.isfinite(values).all()
    except (ValueError, TypeError):
        return False


def calculate_camera_center(rotation, translation):
    """Calculate camera center C = -R.T @ T from serialized rotation and translation."""
    rotation_values = np.array([float(x) for x in str(rotation).split(";")])
    translation_values = np.array([float(x) for x in str(translation).split(";")])

    if rotation_values.size != 9 or translation_values.size != 3:
        raise ValueError("Rotation must contain 9 values and translation must contain 3 values.")
    if not np.isfinite(rotation_values).all() or not np.isfinite(translation_values).all():
        raise ValueError("Rotation and translation values must be finite numbers.")

    rotation_matrix = rotation_values.reshape(3, 3)
    return -rotation_matrix.T @ translation_values


def download_labels(out_dir="/content"):
    """Download train_labels.csv from Kaggle (requires KAGGLE_API_TOKEN)."""
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run([
        "kaggle", "competitions", "download",
        "-c", COMPETITION, "-f", "train_labels.csv", "-p", out_dir,
    ], check=True)


def _image_exists(folder, dataset, image_name):
    plain = os.path.join(folder, image_name)
    nested = os.path.join(folder, "train", dataset, image_name)
    return os.path.isfile(plain) or os.path.isfile(nested)


def download_dataset_images(dataset, image_names, root="/content/train"):
    """Download one dataset's images from Kaggle, skipping files already present.

    Images are stored in ``root/<dataset>``. Downloaded zip archives are
    extracted and removed. Returns the destination folder.
    """
    folder = os.path.join(root, dataset)
    os.makedirs(folder, exist_ok=True)

    for image_name in image_names:
        if _image_exists(folder, dataset, image_name):
            continue

        subprocess.run([
            "kaggle", "competitions", "download",
            "-c", COMPETITION,
            "-f", f"train/{dataset}/{image_name}",
            "-p", folder, "-q",
        ], check=True)

        zip_path = os.path.join(folder, image_name + ".zip")
        if os.path.exists(zip_path):
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(folder)
            os.remove(zip_path)

    return folder


def count_found_images(folder, dataset, image_names):
    """Count images found in the expected or nested folder."""
    return sum(_image_exists(folder, dataset, name) for name in image_names)


def flatten_dataset_images(folder, dataset, image_names):
    """Move Kaggle-extracted nested images to the folder expected by OpenCV."""
    nested = os.path.join(folder, "train", dataset)
    for name in image_names:
        destination = os.path.join(folder, name)
        source = os.path.join(nested, name)
        if not os.path.isfile(destination) and os.path.isfile(source):
            shutil.copy2(source, destination)
    missing = [name for name in image_names
               if not os.path.isfile(os.path.join(folder, name))]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} images in {folder}; examples: {missing[:3]}"
        )
    return folder


# ---------------------------------------------------------------------------
# Validation subsets (shared subset schema)
# ---------------------------------------------------------------------------

def to_subset_schema(df, image_root):
    """Convert a labels table to the subset schema described in the module docstring.

    Existing ``image_id``, ``scene_id`` and ``image_path`` columns are kept;
    missing ones are derived from ``dataset``, ``scene`` and ``image``.
    """
    missing = [column for column in REQUIRED_SUBSET_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Subset table is missing required columns: {missing}")

    out = df.copy().reset_index(drop=True)
    if "image_id" not in out.columns:
        out["image_id"] = out["dataset"] + "/" + out["image"]
    if "scene_id" not in out.columns:
        is_outlier = out["scene"] == OUTLIER_LABEL
        out["scene_id"] = np.where(
            is_outlier, OUTLIER_LABEL, out["dataset"] + "/" + out["scene"].astype(str)
        )
    if "image_path" not in out.columns:
        out["image_path"] = [
            os.path.join(image_root, dataset, image)
            for dataset, image in zip(out["dataset"], out["image"])
        ]
    if out["image_id"].duplicated().any():
        raise ValueError("Subset contains duplicated image identifiers.")
    return out


def subset_from_datasets(df, dataset_names, image_root):
    """Build a validation subset that contains every image of the given datasets."""
    selected = select_datasets(df, dataset_names)
    if selected.empty:
        raise ValueError(f"No images found for datasets {list(dataset_names)}.")
    return to_subset_schema(selected, image_root)


def load_subset_split(split_csv, image_root):
    """Load a validation subset from a split file (interface for ``noisy_subset``).

    The split file is produced by the subset-construction module and must
    contain at least the ``dataset``, ``scene`` and ``image`` columns. Images
    are expected under ``<image_root>/<dataset>/<image>`` unless the file
    already provides an ``image_path`` column.
    """
    return to_subset_schema(pd.read_csv(split_csv), image_root)


def subset_inputs(subset_df):
    """Return ``(image_ids, path_lookup, scene_map)`` for the baseline pipeline."""
    image_ids = subset_df["image_id"].tolist()
    path_lookup = dict(zip(subset_df["image_id"], subset_df["image_path"]))
    scene_map = dict(zip(subset_df["image_id"], subset_df["scene_id"]))
    return image_ids, path_lookup, scene_map


def check_subset_files(subset_df):
    """Return the identifiers of subset images whose files are missing."""
    return [
        image_id for image_id, path in zip(subset_df["image_id"], subset_df["image_path"])
        if not os.path.isfile(path)
    ]


# ---------------------------------------------------------------------------
# Synthetic data for local smoke tests
# ---------------------------------------------------------------------------

def _random_texture(rng, height, width):
    """Create a textured RGB image with shapes that SIFT can detect and match."""
    import cv2

    canvas = rng.integers(0, 60, (height, width, 3), dtype=np.uint8)
    for _ in range(140):
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        if rng.random() < 0.5:
            cv2.circle(canvas, (x, y), int(rng.integers(4, 30)), color, -1)
        else:
            cv2.rectangle(canvas, (x, y),
                          (x + int(rng.integers(-40, 40)), y + int(rng.integers(-40, 40))),
                          color, -1)
    return cv2.GaussianBlur(canvas, (3, 3), 0)


def _random_view(rng, texture, width, height, strength=0.08):
    """Warp a texture with a random homography to imitate a new viewpoint."""
    import cv2

    tex_h, tex_w = texture.shape[:2]
    corners = np.float32([[0, 0], [tex_w, 0], [tex_w, tex_h], [0, tex_h]])
    jitter = rng.uniform(-strength, strength, (4, 2)) * [tex_w, tex_h]
    homography = cv2.getPerspectiveTransform(corners, np.float32(corners + jitter))
    warped = cv2.warpPerspective(texture, homography, (tex_w, tex_h),
                                 borderMode=cv2.BORDER_REFLECT)
    return cv2.resize(warped, (width, height), interpolation=cv2.INTER_AREA)


def make_synthetic_subsets(out_dir, image_size=(480, 360), seed=0):
    """Create synthetic stand-ins for the three validation subsets.

    This is used only for local smoke tests when the Kaggle images are not
    available. Each scene is a random planar texture and each of its images is
    the texture seen through a random homography, so same-scene images share
    matchable SIFT features while different scenes do not.

    The generated subsets mirror the real ones in structure:

    - ``stairs``: one dataset with two scenes.
    - ``imc2023_haiper``: one dataset with three scenes.
    - ``noisy_subset``: both datasets plus unrelated outlier images, written
      as a split CSV and loaded through :func:`load_subset_split`, exactly as
      the real split file would be.

    Returns
    -------
    dict
        Maps the subset name to a table in the subset schema.
    """
    import cv2

    rng = np.random.default_rng(seed)
    width, height = image_size
    image_root = os.path.join(out_dir, "train")
    layout = {
        "stairs": {"stairs_split_1": 6, "stairs_split_2": 5},
        "imc2023_haiper": {"fountain": 6, "bike": 4, "chairs": 4},
        "synthetic_other": {OUTLIER_LABEL: 4},
    }

    rows = []
    for dataset, scenes in layout.items():
        folder = os.path.join(image_root, dataset)
        os.makedirs(folder, exist_ok=True)
        for scene, count in scenes.items():
            texture = _random_texture(rng, int(height * 1.2), int(width * 1.2))
            for index in range(count):
                if scene == OUTLIER_LABEL:  # Every outlier gets its own texture.
                    texture = _random_texture(rng, int(height * 1.2), int(width * 1.2))
                image = _random_view(rng, texture, width, height)
                name = f"{scene}_{index:03d}.png"
                cv2.imwrite(os.path.join(folder, name), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                rows.append({"dataset": dataset, "scene": scene, "image": name})

    labels = pd.DataFrame(rows)
    split_path = os.path.join(out_dir, "splits", "noisy_subset.csv")
    os.makedirs(os.path.dirname(split_path), exist_ok=True)
    labels.to_csv(split_path, index=False)

    return {
        "stairs": subset_from_datasets(labels, ["stairs"], image_root),
        "imc2023_haiper": subset_from_datasets(labels, ["imc2023_haiper"], image_root),
        "noisy_subset": load_subset_split(split_path, image_root),
    }


# noisy_subset construction -------------------------------------------------------------

def build_noisy_subset(
    df_labels: pd.DataFrame,
    n_outliers: int = 10,
    seed: int = 42,
    dataset_col: str = "dataset",
    scene_col: str = "scene",
) -> pd.DataFrame:
    """
    Combine the 'stairs' and 'imc2023_haiper' subsets and append outlier images
    sampled from distinct external scenes (at most 1 image per scene) using a fixed seed.
    """
    target_datasets = ["stairs", "imc2023_haiper"]

    # 1. Select the two main subsets while preserving original columns
    main_df = df_labels[df_labels[dataset_col].isin(target_datasets)].copy()
    main_df["gt_label"] = (
        main_df[dataset_col].astype(str) + "__" + main_df[scene_col].astype(str)
    )
    main_df["is_outlier"] = False

    # 2. Sample at most 1 image per (dataset, scene) pair from the external pool
    other_df = df_labels[~df_labels[dataset_col].isin(target_datasets)].copy()
    unique_scene_pool = (
        other_df.sample(frac=1.0, random_state=seed)
        .drop_duplicates(subset=[dataset_col, scene_col])
        .copy()
    )

    if len(unique_scene_pool) < n_outliers:
        raise ValueError(
            f"Not enough unique external scenes: requested={n_outliers}, available={len(unique_scene_pool)}"
        )

    outliers_df = unique_scene_pool.head(n_outliers).copy()

    # keep the original scene label seperatly and mark images as outliers for shared subset schema 
    outliers_df["original_scene"] = outliers_df[scene_col]
    outliers_df[scene_col] = "outliers"

    # Assign unique labels so outliers are not treated as a single cluster in ARI / Pairwise F1
    outliers_df["gt_label"] = [f"outlier_{i}" for i in range(len(outliers_df))]
    outliers_df["is_outlier"] = True

    # 3. Combine into a single DataFrame
    noisy_subset = pd.concat([main_df, outliers_df], ignore_index=True)
    return noisy_subset


# Resizing Images -------------------------------------------------------------

"""
def load_and_resize_image(
    image_path: str, max_size: int | None = None
) -> tuple[np.ndarray, float]:

   
    Load an image in RGB format. If max_size is provided, resize the image
    while preserving its aspect ratio so that the longest side equals max_size.
    Images already smaller than or equal to max_size are not upscaled.

    Args:
        image_path: Path to the image file.
        max_size: Maximum length for the longest image dimension.
            If None, keep the original resolution.

    Returns:
        image_rgb: Loaded (and optionally resized) image of shape (H, W, 3).
        scale: Applied resize factor (new_size / original_size).
            Divide resized keypoint coordinates by this value to map back
            to the original image dimensions.
   
            

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]

    if max_size is None or max(h, w) <= max_size:
        return image_rgb, 1.0

    scale = max_size / max(h, w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    resized_rgb = cv2.resize(
        image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA
    )
    return resized_rgb, scale

"""
# Resizing Images - Updated -------------------------------------------------------------

def resize_image(
    image: np.ndarray, max_size: int | None = None
) -> tuple[np.ndarray, float]:

    h, w = image.shape[:2]

    if max_size is None or max(h, w) <= max_size:
        return image, 1.0

    scale = max_size / max(h, w)

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized_image = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    return resized_image, scale

def load_and_resize_image(
    image_path: str, max_size: int | None = None
) -> tuple[np.ndarray, float]:

    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise FileNotFoundError(
            f"Could not read image: {image_path}"
        )

    image_rgb = cv2.cvtColor(
        image_bgr, cv2.COLOR_BGR2RGB
    )

    return resize_image(image_rgb, max_size)