"""Tissue detection to drop background tiles.

Most of a whole slide image is empty glass, which scans as bright near white
pixels. Running a model on those tiles wastes time, so before inference we
estimate how much of each tile holds actual tissue and discard the ones that
are almost all background. The estimate uses a simple brightness threshold:
tissue absorbs stain and reads darker than the bright background, so any pixel
below a luminance cutoff counts as tissue.
"""

from __future__ import annotations

import numpy as np

from .tiling import Tile


def _to_luminance(patch: np.ndarray) -> np.ndarray:
    """Reduce a patch to a single brightness channel in the range [0, 1]."""
    arr = patch.astype(np.float64)

    if arr.ndim == 3:
        # Standard luminance weights for an RGB image. If there are more than
        # three channels (for example RGBA) we use the first three.
        rgb = arr[:, :, :3]
        lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    else:
        lum = arr

    # Normalise 8 bit data to [0, 1]. Float data already in [0, 1] is left as is.
    if lum.max() > 1.0:
        lum = lum / 255.0
    return lum


def tissue_fraction(patch: np.ndarray, luminance_threshold: float = 0.8) -> float:
    """Return the fraction of pixels in a patch that look like tissue.

    A pixel counts as tissue when its normalised brightness is below the
    threshold, since stained tissue is darker than the bright glass background.

    Args:
        patch: A tile array, grayscale or color.
        luminance_threshold: Brightness cutoff in [0, 1]. Pixels darker than this
            are tissue.

    Returns:
        A value in [0, 1] giving the proportion of tissue pixels.
    """
    lum = _to_luminance(patch)
    tissue_mask = lum < luminance_threshold
    return float(tissue_mask.mean())


def is_tissue(
    patch: np.ndarray,
    min_tissue_fraction: float = 0.1,
    luminance_threshold: float = 0.8,
) -> bool:
    """Decide whether a patch holds enough tissue to be worth processing."""
    return tissue_fraction(patch, luminance_threshold) >= min_tissue_fraction


def filter_background_tiles(
    tiles: list[Tile],
    min_tissue_fraction: float = 0.1,
    luminance_threshold: float = 0.8,
) -> list[Tile]:
    """Keep only the tiles that contain a meaningful amount of tissue.

    The returned list preserves the order of the input and every tile keeps its
    original coordinates, so kept tiles still map back to the same place in the
    source image.
    """
    return [
        tile
        for tile in tiles
        if is_tissue(tile.data, min_tissue_fraction, luminance_threshold)
    ]
