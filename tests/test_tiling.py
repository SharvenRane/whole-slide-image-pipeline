import numpy as np
import pytest

from src.tiling import (
    Tile,
    tile_image,
    stitch_tiles,
    count_tiles_along_axis,
)


def _synthetic_image(h, w, channels=None, seed=0):
    rng = np.random.default_rng(seed)
    if channels is None:
        return rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    return rng.integers(0, 256, size=(h, w, channels), dtype=np.uint8)


# ---- count_tiles_along_axis ----

def test_count_exact_multiple_no_overlap():
    # length 100, tile 25, stride 25 -> exactly 4 tiles, no remainder.
    assert count_tiles_along_axis(100, 25, 25) == 4


def test_count_with_remainder_adds_pinned_tile():
    # length 110, tile 25, stride 25 -> 4 full starts cover to 100, one pinned.
    assert count_tiles_along_axis(110, 25, 25) == 5


def test_count_single_tile_when_length_equals_tile():
    assert count_tiles_along_axis(32, 32, 16) == 1


def test_count_rejects_tile_bigger_than_length():
    with pytest.raises(ValueError):
        count_tiles_along_axis(10, 20, 5)


# ---- tiling then stitching reconstructs the image ----

@pytest.mark.parametrize("overlap", [0, 8, 16, 24])
def test_roundtrip_grayscale_exact_multiple(overlap):
    img = _synthetic_image(128, 128)
    tiles = tile_image(img, tile_size=32, overlap=overlap)
    recon = stitch_tiles(tiles, img.shape, dtype=img.dtype)
    assert recon.shape == img.shape
    assert np.array_equal(recon, img)


@pytest.mark.parametrize("overlap", [0, 5, 10])
def test_roundtrip_grayscale_with_remainder(overlap):
    # Size not divisible by stride forces a pinned final tile.
    img = _synthetic_image(100, 137)
    tiles = tile_image(img, tile_size=32, overlap=overlap)
    recon = stitch_tiles(tiles, img.shape, dtype=img.dtype)
    assert np.array_equal(recon, img)


@pytest.mark.parametrize("overlap", [0, 8, 16])
def test_roundtrip_color_image(overlap):
    img = _synthetic_image(96, 160, channels=3)
    tiles = tile_image(img, tile_size=32, overlap=overlap)
    recon = stitch_tiles(tiles, img.shape, dtype=img.dtype)
    assert recon.shape == img.shape
    assert np.array_equal(recon, img)


def test_roundtrip_float_image_is_exact():
    rng = np.random.default_rng(3)
    img = rng.random((64, 64)).astype(np.float64)
    tiles = tile_image(img, tile_size=16, overlap=8)
    recon = stitch_tiles(tiles, img.shape, dtype=img.dtype)
    np.testing.assert_allclose(recon, img)


# ---- coordinates map back correctly ----

def test_tiles_cover_full_image_and_have_right_size():
    img = _synthetic_image(100, 100)
    tile_size = 32
    tiles = tile_image(img, tile_size=tile_size, overlap=16)
    # Every tile is the requested size and stays inside the image.
    for t in tiles:
        assert t.data.shape == (tile_size, tile_size)
        assert 0 <= t.row <= img.shape[0] - tile_size
        assert 0 <= t.col <= img.shape[1] - tile_size
    # The union of tile footprints reaches both far edges.
    max_row_end = max(t.row + tile_size for t in tiles)
    max_col_end = max(t.col + tile_size for t in tiles)
    assert max_row_end == img.shape[0]
    assert max_col_end == img.shape[1]


def test_tile_data_matches_source_at_its_coordinates():
    img = _synthetic_image(80, 112, channels=3, seed=7)
    tile_size = 24
    tiles = tile_image(img, tile_size=tile_size, overlap=8)
    for t in tiles:
        expected = img[t.row : t.row + tile_size, t.col : t.col + tile_size]
        assert np.array_equal(t.data, expected)


def test_grid_indices_are_consistent_and_row_major():
    img = _synthetic_image(96, 96)
    tiles = tile_image(img, tile_size=32, overlap=0)
    n_rows = len({t.index_row for t in tiles})
    n_cols = len({t.index_col for t in tiles})
    assert n_rows * n_cols == len(tiles)
    # Row major: index advances over columns first.
    order = [(t.index_row, t.index_col) for t in tiles]
    assert order == sorted(order)


def test_first_and_last_tile_anchor_to_corners():
    img = _synthetic_image(70, 90)
    tile_size = 32
    tiles = tile_image(img, tile_size=tile_size, overlap=10)
    first = tiles[0]
    last = tiles[-1]
    assert (first.row, first.col) == (0, 0)
    assert (last.row, last.col) == (img.shape[0] - tile_size, img.shape[1] - tile_size)


# ---- error handling ----

def test_overlap_must_be_smaller_than_tile():
    img = _synthetic_image(40, 40)
    with pytest.raises(ValueError):
        tile_image(img, tile_size=16, overlap=16)


def test_stitch_rejects_empty_tiles():
    with pytest.raises(ValueError):
        stitch_tiles([], (10, 10))


def test_stitch_detects_uncovered_pixels():
    img = _synthetic_image(64, 64)
    tiles = tile_image(img, tile_size=32, overlap=0)
    # Drop one tile so part of the canvas is never written.
    with pytest.raises(ValueError):
        stitch_tiles(tiles[:-1], img.shape, dtype=img.dtype)
