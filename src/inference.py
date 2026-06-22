"""Per tile inference and a full tile, filter, run, stitch pipeline.

The model here is deliberately small and callable on a single CPU. It takes one
tile and returns a per pixel output of the same height and width, which is the
common shape for a segmentation head in slide analysis. The pipeline ties the
pieces together: tile the slide, drop background, run the model on the survivors,
and paint the outputs back onto a full size canvas at the right coordinates.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from .tiling import Tile, tile_image, stitch_tiles
from .tissue import filter_background_tiles


class MeanIntensityModel(nn.Module):
    """A tiny segmentation style model with no learnable randomness.

    It returns, for every pixel, the mean brightness of the tile it belongs to.
    The point is not accuracy but a deterministic, shape preserving output we can
    reason about in tests: the output tile has the same height and width as the
    input tile, so stitched coordinates are easy to verify.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x has shape (batch, channels, H, W). Average channels then broadcast a
        # per image mean back across the spatial dimensions.
        per_image_mean = x.mean(dim=(1, 2, 3), keepdim=True)
        ones = torch.ones(
            (x.shape[0], 1, x.shape[2], x.shape[3]),
            dtype=x.dtype,
            device=x.device,
        )
        return ones * per_image_mean


def _patch_to_tensor(patch: np.ndarray) -> torch.Tensor:
    """Turn an (H, W) or (H, W, C) patch into a (1, C, H, W) float tensor."""
    arr = patch.astype(np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    chw = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(chw)[None, ...]


def run_tile_model(
    tile: Tile,
    model: nn.Module,
) -> Tile:
    """Run the model on one tile and return a new tile carrying the output.

    The output tile keeps the input tile's coordinates and grid indices so it can
    be stitched back exactly where it came from. The model output is squeezed to
    a 2D (H, W) array, matching a single channel segmentation map.
    """
    model.eval()
    with torch.no_grad():
        out = model(_patch_to_tensor(tile.data))
    # out is (1, 1, H, W). Collapse to (H, W).
    out_np = out[0, 0].cpu().numpy()
    return Tile(
        data=out_np,
        row=tile.row,
        col=tile.col,
        index_row=tile.index_row,
        index_col=tile.index_col,
    )


def run_pipeline(
    image: np.ndarray,
    tile_size: int,
    overlap: int = 0,
    model: nn.Module | None = None,
    min_tissue_fraction: float = 0.1,
    luminance_threshold: float = 0.8,
) -> dict:
    """Tile a slide, drop background, run a model, and stitch the result.

    Background tiles that are filtered out leave a hole in the stitched canvas,
    so those pixels are reported separately through a coverage mask rather than
    being invented. The result is returned as a dictionary so callers can inspect
    each stage.

    Returns a dict with keys:
        n_tiles: total tiles produced by tiling.
        n_tissue_tiles: tiles kept after background filtering.
        output: stitched output canvas, shape (H, W), float.
        coverage: boolean mask, True where at least one kept tile wrote a value.
        tiles: the list of output tiles (with coordinates) that were run.
    """
    if model is None:
        model = MeanIntensityModel()

    tiles = tile_image(image, tile_size, overlap)
    tissue_tiles = filter_background_tiles(
        tiles, min_tissue_fraction, luminance_threshold
    )

    output_tiles = [run_tile_model(t, model) for t in tissue_tiles]

    height, width = image.shape[0], image.shape[1]
    output = np.zeros((height, width), dtype=np.float64)
    coverage = np.zeros((height, width), dtype=bool)

    if output_tiles:
        # Paint only where tissue tiles exist; stitch the covered region so
        # overlaps average correctly.
        accum = np.zeros((height, width), dtype=np.float64)
        weight = np.zeros((height, width), dtype=np.float64)
        for t in output_tiles:
            r0, c0 = t.row, t.col
            r1, c1 = r0 + t.height, c0 + t.width
            accum[r0:r1, c0:c1] += t.data
            weight[r0:r1, c0:c1] += 1.0
            coverage[r0:r1, c0:c1] = True
        covered = weight > 0
        output[covered] = accum[covered] / weight[covered]

    return {
        "n_tiles": len(tiles),
        "n_tissue_tiles": len(tissue_tiles),
        "output": output,
        "coverage": coverage,
        "tiles": output_tiles,
    }
