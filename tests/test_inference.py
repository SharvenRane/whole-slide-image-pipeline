import numpy as np
import torch

from src.tiling import tile_image
from src.inference import (
    MeanIntensityModel,
    run_tile_model,
    run_pipeline,
)


def test_model_preserves_tile_shape():
    model = MeanIntensityModel()
    x = torch.rand(1, 3, 32, 48)
    out = model(x)
    assert out.shape == (1, 1, 32, 48)


def test_run_tile_model_keeps_coordinates_and_size():
    img = np.full((64, 64, 3), 100, dtype=np.uint8)
    tiles = tile_image(img, tile_size=32, overlap=0)
    model = MeanIntensityModel()
    t = tiles[2]
    out = run_tile_model(t, model)
    assert out.data.shape == (32, 32)
    assert (out.row, out.col) == (t.row, t.col)
    assert (out.index_row, out.index_col) == (t.index_row, t.index_col)


def test_mean_intensity_output_matches_tile_mean():
    img = np.full((32, 32, 3), 80, dtype=np.uint8)
    tiles = tile_image(img, tile_size=32, overlap=0)
    out = run_tile_model(tiles[0], MeanIntensityModel())
    # A constant tile of value 80 should yield a constant output of 80.
    np.testing.assert_allclose(out.data, 80.0)


def test_pipeline_counts_and_filters():
    # Left half tissue, right half background.
    img = np.full((64, 128, 3), 255, dtype=np.uint8)
    img[:, :64, :] = 40
    result = run_pipeline(
        img, tile_size=32, overlap=0, min_tissue_fraction=0.5
    )
    assert result["n_tiles"] == 8
    assert result["n_tissue_tiles"] == 4
    assert result["output"].shape == (64, 128)


def test_pipeline_coverage_marks_only_tissue_region():
    img = np.full((64, 128, 3), 255, dtype=np.uint8)
    img[:, :64, :] = 40  # tissue on the left
    result = run_pipeline(
        img, tile_size=32, overlap=0, min_tissue_fraction=0.5
    )
    cov = result["coverage"]
    # Left half covered, right half left untouched.
    assert cov[:, :64].all()
    assert not cov[:, 64:].any()
    # Output is the tissue brightness where covered and zero elsewhere.
    np.testing.assert_allclose(result["output"][:, :64], 40.0)
    np.testing.assert_allclose(result["output"][:, 64:], 0.0)


def test_pipeline_coordinates_map_back():
    # Tissue only in the bottom right quadrant.
    img = np.full((64, 64, 3), 255, dtype=np.uint8)
    img[32:, 32:, :] = 50
    result = run_pipeline(
        img, tile_size=32, overlap=0, min_tissue_fraction=0.5
    )
    assert result["n_tissue_tiles"] == 1
    t = result["tiles"][0]
    assert (t.row, t.col) == (32, 32)
    # The output value lands exactly in the bottom right block of the canvas.
    np.testing.assert_allclose(result["output"][32:, 32:], 50.0)
    np.testing.assert_allclose(result["output"][:32, :], 0.0)
    np.testing.assert_allclose(result["output"][:, :32], 0.0)


def test_pipeline_on_blank_slide_runs_no_tiles():
    img = np.full((64, 64, 3), 255, dtype=np.uint8)
    result = run_pipeline(img, tile_size=32, overlap=0, min_tissue_fraction=0.1)
    assert result["n_tissue_tiles"] == 0
    assert result["tiles"] == []
    assert not result["coverage"].any()
    np.testing.assert_allclose(result["output"], 0.0)


def test_pipeline_with_overlap_averages_consistently():
    # A constant tissue image: overlap averaging must reproduce the constant.
    img = np.full((96, 96, 3), 60, dtype=np.uint8)
    result = run_pipeline(
        img, tile_size=32, overlap=16, min_tissue_fraction=0.5
    )
    assert result["coverage"].all()
    np.testing.assert_allclose(result["output"], 60.0)
