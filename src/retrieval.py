#DINOv2 Embeddings Extraction ---------------------------------------------------

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torchvision import transforms
from PIL import Image

from .data import load_and_resize_image


def load_dinov2_model(device=None):
    """Load the pretrained DINOv2 model."""

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = torch.hub.load(
        "facebookresearch/dinov2",
        "dinov2_vits14",
        trust_repo=True
    )

    model = model.to(device).eval()

    return model


@torch.inference_mode()
def extract_dinov2_embeddings(
    image_ids,
    path_lookup,
    model,
    image_size=224,
    batch_size=8
):
    """Extract L2-normalized global image embeddings."""

    if len(image_ids) == 0:
        raise ValueError("No images provided.")

    if image_size < 14 or image_size % 14 != 0:
        raise ValueError("Image size must be a multiple of 14.")

    if batch_size < 1:
        raise ValueError("Batch size must be positive.")

    device = next(model.parameters()).device

    transform = transforms.Compose([
        transforms.Resize(
            (image_size, image_size),
            interpolation=transforms.InterpolationMode.BICUBIC
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    embeddings = []

    for start in range(0, len(image_ids), batch_size):

        batch_ids = image_ids[start:start + batch_size]
        batch_images = []

        for image_id in batch_ids:

            image_path = path_lookup[image_id]

            image_rgb, _ = load_and_resize_image(image_path)

            image = Image.fromarray(image_rgb)

            batch_images.append(transform(image))

        batch = torch.stack(batch_images).to(device)

        features = model.forward_features(batch)

        descriptors = features["x_norm_clstoken"]

        descriptors = F.normalize(
            descriptors.float(), p=2, dim=1
        )

        embeddings.append(descriptors.cpu().numpy())

    return np.concatenate(embeddings, axis=0)

# Cosine Similarity Calculation ---------------------------------

def compute_cosine_similarity(embeddings):
    """Compute pairwise cosine similarities between image embeddings."""

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2 or embeddings.size == 0:
        raise ValueError("Embeddings must be a non-empty 2D array.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid values.")

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)

    if np.any(norms == 0):
        raise ValueError("Embeddings contain zero vectors.")

    normalized_embeddings = embeddings / norms

    similarity_matrix = (
        normalized_embeddings @ normalized_embeddings.T
    )

    return np.clip(similarity_matrix, -1.0, 1.0)


# Top-k Candidate Pair Selection -------------------------------

def generate_topk_candidate_pairs(image_ids, similarity_matrix, k=10):
    """Generate unique candidate pairs using top-k similarities."""

    n_images = len(image_ids)

    similarity_matrix = np.asarray(similarity_matrix, dtype=np.float32)

    if similarity_matrix.shape != (n_images, n_images):
        raise ValueError("Invalid similarity matrix shape.")

    if not np.isfinite(similarity_matrix).all():
        raise ValueError("Similarity matrix contains invalid values.")

    if len(set(image_ids)) != n_images:
        raise ValueError("Image IDs must be unique.")

    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer.")

    if n_images < 2:
        return pd.DataFrame(columns=["image1", "image2"])

    k = min(k, n_images - 1)

    similarities = similarity_matrix.copy()

    np.fill_diagonal(similarities, -np.inf)

    candidate_pairs = set()

    for i in range(n_images):

        top_indices = np.argsort(
            -similarities[i], kind="stable"
        )[:k]

        for j in top_indices:

            pair = (min(i, j), max(i, j))

            candidate_pairs.add(pair)

    return pd.DataFrame(
        [(image_ids[i], image_ids[j])
         for i, j in sorted(candidate_pairs)],
        columns=["image1", "image2"]
    )