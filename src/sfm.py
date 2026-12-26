import cv2
import numpy as np
import os
import pycolmap
from pathlib import Path

from src.models import candidate_pairs


def prepare_sfm_data(
    image_ids,
    path_lookup,
    matcher,
    pairs=None,
    verbose=False
):
    """Prepare image features and matches for SfM integration."""

    image_ids = list(image_ids)

    if len(set(image_ids)) != len(image_ids):
        raise ValueError("Duplicate image IDs found.")

    keypoints = {}
    image_sizes = {}
    matches = {}

    selected_pairs = candidate_pairs(image_ids, pairs)

    # Extract keypoints and original image sizes
    for image_id in image_ids:
        image_path = path_lookup[image_id]

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")

        height, width = image.shape[:2]

        image_sizes[image_id] = (width, height)

        features = matcher.extract(image_path)

        keypoints[image_id] = np.asarray(
            features["keypoints"]
        ).copy()

    # Extract matching keypoint indices
    for index, (image1, image2) in enumerate(
        selected_pairs, start=1
    ):
        indices = matcher.match_indices(
            path_lookup[image1],
            path_lookup[image2]
        )

        indices = np.asarray(indices, dtype=np.int64)

        if indices.ndim != 2 or indices.shape[1] != 2:
            raise ValueError("Invalid match shape.")

        if len(indices) > 0:
            if (
                np.any(indices < 0)
                or np.any(indices[:, 0] >= len(keypoints[image1]))
                or np.any(indices[:, 1] >= len(keypoints[image2]))
            ):
                raise ValueError("Invalid keypoint indices.")

        matches[(image1, image2)] = indices.copy()

        if verbose and index % 20 == 0:
            print(f"Matched {index}/{len(selected_pairs)} pairs")

    return {
        "image_ids": image_ids,
        "keypoints": keypoints,
        "image_sizes": image_sizes,
        "matches": matches
    }

# -----------------------------------------------------------------------

def create_sfm_database(
    sfm_data,
    path_lookup,
    database_path
):
    """Write custom keypoints and matches to a COLMAP database."""

    database_path = Path(database_path)

    if database_path.exists():
        raise FileExistsError(
            f"Database already exists: {database_path}"
        )

    database_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Resolve original image paths
    image_paths = {
        image_id: Path(path_lookup[image_id]).resolve()
        for image_id in sfm_data["image_ids"]
    }

    image_root = Path(os.path.commonpath([
        str(path.parent)
        for path in image_paths.values()
    ]))

    image_names = {
        image_id: path.relative_to(image_root).as_posix()
        for image_id, path in image_paths.items()
    }


    # Create an empty COLMAP database
    with pycolmap.Database.open(str(database_path)):
        pass

    # Import images and initialize camera parameters
    pycolmap.import_images(
        database_path=str(database_path),
        image_path=str(image_root),
        camera_mode=pycolmap.CameraMode.PER_IMAGE,
        image_names=list(image_names.values())
    )

    image_id_mapping = {}

    with pycolmap.Database.open(str(database_path)) as db:

        # Write keypoints
        for image_id in sfm_data["image_ids"]:

            image = db.read_image_with_name(
                image_names[image_id]
            )

            if image is None:
                raise ValueError(
                    f"Image not imported: {image_id}"
                )

            colmap_id = image.image_id

            image_id_mapping[image_id] = colmap_id

            camera = db.read_camera(image.camera_id)

            if (camera.width, camera.height) != sfm_data["image_sizes"][image_id]:
                raise ValueError(
                    f"Image size mismatch: {image_id}"
                )

            keypoints = np.asarray(
                sfm_data["keypoints"][image_id],
                dtype=np.float32
            ) + 0.5

            db.write_keypoints(
                colmap_id,
                keypoints
            )

        # Write matching indices
        for (image1, image2), indices in sfm_data["matches"].items():

            if len(indices) == 0:
                continue

            db.write_matches(
                image_id_mapping[image1],
                image_id_mapping[image2],
                np.asarray(indices, dtype=np.uint32)
            )

    return {
        "database_path": database_path,
        "image_root": image_root,
        "image_id_mapping": image_id_mapping
    }

#-----------------------------------------------------------------------
def verify_sfm_matches(database_path):
    """Run geometric verification on custom feature matches."""

    database_path = Path(database_path)

    if not database_path.exists():
        raise FileNotFoundError(
            f"Database not found: {database_path}"
        )

    # Read raw matching statistics
    with pycolmap.Database.open(str(database_path)) as db:

        raw_pairs = db.num_matched_image_pairs()
        raw_matches = db.num_matches()

    if raw_matches == 0:
        raise ValueError("No matches found in the database.")

    # Run geometric verification
    pycolmap.geometric_verification(
        database_path=str(database_path)
    )

    # Read verified matching statistics
    with pycolmap.Database.open(str(database_path)) as db:

        _, inlier_counts = (
            db.read_two_view_geometry_num_inliers()
        )

        verified_pairs = sum(
            count > 0 for count in inlier_counts
        )

        inlier_matches = int(sum(inlier_counts))

    inlier_ratio = inlier_matches / raw_matches

    return {
        "raw_pairs": raw_pairs,
        "raw_matches": raw_matches,
        "verified_pairs": verified_pairs,
        "inlier_matches": inlier_matches,
        "inlier_ratio": inlier_ratio
    }

# -----------------------------------------------------------------------
def run_sfm_reconstruction(
    sfm_database,
    output_path
):
    """Run incremental SfM using custom verified matches."""

    database_path = Path(
        sfm_database["database_path"]
    )

    image_root = Path(
        sfm_database["image_root"]
    )

    output_path = Path(output_path)

    if not database_path.exists():
        raise FileNotFoundError(
            "COLMAP database not found."
        )

    if not image_root.is_dir():
        raise FileNotFoundError(
            "Image directory not found."
        )

    # Check geometrically verified matches
    with pycolmap.Database.open(str(database_path)) as db:

        if db.num_inlier_matches() == 0:
            raise ValueError(
                "No geometrically verified matches found."
            )

    # Create reconstruction output directory
    output_path.mkdir(
        parents=True,
        exist_ok=True
    )

    if any(output_path.iterdir()):
        raise ValueError(
            "Reconstruction output directory must be empty."
        )

    # Run incremental reconstruction
    reconstructions = pycolmap.incremental_mapping(
        database_path=str(database_path),
        image_path=str(image_root),
        output_path=str(output_path)
    )

    return reconstructions