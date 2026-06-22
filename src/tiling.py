"""Tiling and stitching for large images.

A whole slide image is far too big to feed through a model in one piece, so we
cut it into a grid of overlapping patches, process each patch, and then place
the results back onto a full size canvas. The functions here keep track of the
exact pixel coordinate of every tile so that stitching is the precise inverse
of tiling.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Tile:
    """A single patch cut out of a larger image.

    Attributes:
        data: The pixel array for this patch. Shape is (tile_h, tile_w) for a
            grayscale image or (tile_h, tile_w, channels) for a color image.
        row: Pixel coordinate of the top edge of the patch in the source image.
        col: Pixel coordinate of the left edge of the patch in the source image.
        index_row: Row position of the tile within the grid of tiles.
        index_col: Column position of the tile within the grid of tiles.
    """

    data: np.ndarray
    row: int
    col: int
    index_row: int
    index_col: int

    @property
    def height(self) -> int:
        return self.data.shape[0]

    @property
    def width(self) -> int:
        return self.data.shape[1]


def count_tiles_along_axis(length: int, tile_size: int, stride: int) -> int:
    """Return how many tile start positions fit along an axis of given length.

    The last tile is pinned to the far edge so that the whole image is covered
    even when the length is not an exact multiple of the stride. That means the
    final stride can be shorter than the others, which is the standard way to
    avoid dropping a strip of pixels on the right or bottom border.
    """
    if length <= 0:
        raise ValueError("length must be positive")
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")
    if tile_size > length:
        raise ValueError("tile_size cannot exceed the image length")

    if length == tile_size:
        return 1
    # Number of full strides that still leave room for one tile, plus the
    # initial tile, plus a pinned final tile if there is leftover.
    n = (length - tile_size) // stride + 1
    last_start = (n - 1) * stride
    if last_start + tile_size < length:
        n += 1
    return n


def _axis_starts(length: int, tile_size: int, stride: int) -> list[int]:
    """Compute the start coordinates of every tile along one axis."""
    n = count_tiles_along_axis(length, tile_size, stride)
    starts = [i * stride for i in range(n)]
    # Pin the last start so the final tile ends exactly on the image edge.
    starts[-1] = length - tile_size
    return starts


def tile_image(image: np.ndarray, tile_size: int, overlap: int = 0) -> list[Tile]:
    """Cut an image into a grid of overlapping tiles.

    Args:
        image: Source array, shape (H, W) or (H, W, C).
        tile_size: Side length in pixels of each square tile.
        overlap: Number of pixels neighbouring tiles share. The stride between
            tile starts is tile_size minus overlap.

    Returns:
        A list of Tile objects in row major order. Every tile has the requested
        size and carries the coordinate of its top left corner.
    """
    if image.ndim not in (2, 3):
        raise ValueError("image must be 2D or 3D")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("overlap must be in the range [0, tile_size)")

    height, width = image.shape[0], image.shape[1]
    stride = tile_size - overlap

    row_starts = _axis_starts(height, tile_size, stride)
    col_starts = _axis_starts(width, tile_size, stride)

    tiles: list[Tile] = []
    for i, row in enumerate(row_starts):
        for j, col in enumerate(col_starts):
            patch = image[row : row + tile_size, col : col + tile_size]
            tiles.append(
                Tile(
                    data=patch.copy(),
                    row=row,
                    col=col,
                    index_row=i,
                    index_col=j,
                )
            )
    return tiles


def stitch_tiles(
    tiles: list[Tile],
    image_shape: tuple[int, ...],
    dtype: np.dtype | None = None,
) -> np.ndarray:
    """Reassemble tiles into a full image, averaging over overlaps.

    Each tile writes its pixels onto a running accumulator. A separate weight
    canvas counts how many tiles touched each pixel, and the final result is the
    accumulator divided by the weights. In regions with no overlap a pixel is
    written by exactly one tile so the original value is recovered exactly. In
    overlapping regions identical source pixels average back to the same value,
    so stitching is the inverse of tiling for any overlap.

    Args:
        tiles: Tiles produced by tile_image (or carrying model outputs that share
            the same coordinates).
        image_shape: Shape of the canvas to fill. Must match the source image.
        dtype: Output dtype. Defaults to the dtype of the first tile.

    Returns:
        The reconstructed image array of shape image_shape.
    """
    if not tiles:
        raise ValueError("cannot stitch an empty list of tiles")

    out_dtype = dtype if dtype is not None else tiles[0].data.dtype

    accumulator = np.zeros(image_shape, dtype=np.float64)
    weights = np.zeros(image_shape[:2], dtype=np.float64)

    for tile in tiles:
        r0, c0 = tile.row, tile.col
        r1, c1 = r0 + tile.height, c0 + tile.width
        accumulator[r0:r1, c0:c1] += tile.data.astype(np.float64)
        weights[r0:r1, c0:c1] += 1.0

    if np.any(weights == 0):
        raise ValueError(
            "tiles do not cover the whole canvas; some pixels were never written"
        )

    # Broadcast the 2D weight map across any channel dimension.
    if accumulator.ndim == 3:
        weights_b = weights[:, :, None]
    else:
        weights_b = weights

    averaged = accumulator / weights_b

    if np.issubdtype(out_dtype, np.integer):
        averaged = np.rint(averaged)
    return averaged.astype(out_dtype)
