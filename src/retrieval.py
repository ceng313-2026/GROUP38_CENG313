#DINOv2 Embeddings Extraction ---------------------------------------------------

import numpy as np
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
