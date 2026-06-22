import numpy as np
import pytest

from src.tiling import tile_image
from src.tissue import tissue_fraction, is_tissue, filter_background_tiles


def _blank_background(h, w, channels=3, value=255):
    return np.full((h, w, channels), value, dtype=np.uint8)


def _solid_tissue(h, w, channels=3, value=40):
    return np.full((h, w, channels), value, dtype=np.uint8)


# ---- tissue_fraction ----

def test_all_white_background_has_no_tissue():
    bg = _blank_background(32, 32)
    assert tissue_fraction(bg) == 0.0


def test_all_dark_tile_is_full_tissue():
    fg = _solid_tissue(32, 32)
    assert tissue_fraction(fg) == 1.0


def test_half_tissue_fraction_is_one_half():
    patch = _blank_background(32, 32)
    patch[:16, :, :] = 40  # darken the top half
    assert tissue_fraction(patch) == pytest.approx(0.5)


def test_grayscale_patch_supported():
    gray = np.full((20, 20), 30, dtype=np.uint8)
    assert tissue_fraction(gray) == 1.0


# ---- background filtering drops empty tiles ----

def test_filter_drops_pure_background_keeps_tissue():
    # Left half tissue, right half background, stitched into one image.
    img = np.full((64, 128, 3), 255, dtype=np.uint8)
    img[:, :64, :] = 40  # tissue on the left
    tiles = tile_image(img, tile_size=32, overlap=0)
    kept = filter_background_tiles(tiles, min_tissue_fraction=0.5)

    # There are 2 rows x 4 cols = 8 tiles; the left two columns are tissue.
    assert len(tiles) == 8
    assert len(kept) == 4
    for t in kept:
        # Every kept tile sits in the tissue (left) region.
        assert t.col + t.width <= 64


def test_filter_keeps_everything_when_threshold_is_zero():
    img = _blank_background(64, 64)
    tiles = tile_image(img, tile_size=32, overlap=0)
    kept = filter_background_tiles(tiles, min_tissue_fraction=0.0)
    assert len(kept) == len(tiles)


def test_filter_drops_everything_on_blank_slide():
    img = _blank_background(64, 64)
    tiles = tile_image(img, tile_size=32, overlap=0)
    kept = filter_background_tiles(tiles, min_tissue_fraction=0.1)
    assert kept == []


def test_kept_tiles_preserve_coordinates():
    img = np.full((64, 64, 3), 255, dtype=np.uint8)
    img[32:, 32:, :] = 40  # tissue only in the bottom right tile
    tiles = tile_image(img, tile_size=32, overlap=0)
    kept = filter_background_tiles(tiles, min_tissue_fraction=0.5)
    assert len(kept) == 1
    t = kept[0]
    assert (t.row, t.col) == (32, 32)
    # The coordinate genuinely maps back to tissue in the source image.
    assert tissue_fraction(img[t.row : t.row + 32, t.col : t.col + 32]) == 1.0


def test_is_tissue_threshold_boundary():
    patch = _blank_background(10, 10)
    patch[:3, :, :] = 40  # 30 percent tissue
    assert is_tissue(patch, min_tissue_fraction=0.3)
    assert not is_tissue(patch, min_tissue_fraction=0.31)
