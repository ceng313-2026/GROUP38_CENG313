import cv2
import numpy as np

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