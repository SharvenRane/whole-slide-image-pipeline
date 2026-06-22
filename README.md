# whole-slide-image-pipeline

A small, tested pipeline for processing whole slide images the way pathology
tools actually do it: cut the giant image into overlapping patches, throw away
the patches that are just empty glass, run a model on what is left, and paint
the results back onto a full size canvas at exactly the right place.

A real whole slide image can be a hundred thousand pixels on a side, far too big
to load into a model in one shot. The standard answer is to work tile by tile.
That introduces two questions this repo answers carefully. How do you cover the
whole image with fixed size tiles when the dimensions are not a clean multiple
of the tile size? And how do you put the tile outputs back together so that the
result lines up with the original, including in the regions where tiles overlap?

Everything runs on CPU with synthetic images, so there is nothing to download.

## How it works

### Tiling

`tile_image` walks a grid of square tiles across the image. The step between
tile starts is `tile_size - overlap`. When the image side is not an exact
multiple of the stride, the final tile in each row and column is pinned to the
far edge so no strip of pixels falls off the border. Each tile is returned as a
`Tile` carrying its pixel data along with the row and column of its top left
corner and its position in the tile grid. Those coordinates are what let the
output map back to the source.

### Tissue filtering

Most of a slide is bright, near white background. `tissue_fraction` converts a
tile to a brightness channel and counts the pixels that read darker than a
luminance cutoff, since stained tissue absorbs light and comes out darker than
the glass. `filter_background_tiles` keeps only the tiles whose tissue fraction
clears a threshold, and it preserves each kept tile's original coordinates so
nothing shifts.

### Per tile inference

`run_tile_model` feeds one tile through a small PyTorch model and returns a new
tile that holds the model output at the same coordinates. The bundled
`MeanIntensityModel` is intentionally simple and deterministic: it returns the
tile's mean brightness at every pixel. That keeps the output shape equal to the
input shape, which is the property the stitching step relies on, and it makes
the behavior easy to reason about. Swap in any model that maps a tile to a same
sized map and the pipeline still works.

### Stitching

`stitch_tiles` lays every tile back onto a blank canvas using its stored
coordinates. It keeps a running sum and a per pixel count, then divides to get
an average. In areas touched by a single tile that average is just the original
value, so tiling followed by stitching returns the input exactly. In overlap
areas the contributing tiles carry identical source pixels, so the average comes
back to the same value. The function also refuses to return a canvas with holes:
if some pixel was never written it raises rather than inventing data.

### Full pipeline

`run_pipeline` chains the stages: tile, filter, run, stitch. Because background
tiles are dropped, the stitched canvas can have regions no tile ever wrote.
Instead of guessing those values, the pipeline returns a boolean `coverage` mask
marking where real output exists, alongside the tile count, the kept tile count,
and the output tiles with their coordinates.

## Layout

```
src/
  tiling.py      tile_image, stitch_tiles, Tile, coordinate math
  tissue.py      tissue_fraction, is_tissue, filter_background_tiles
  inference.py   MeanIntensityModel, run_tile_model, run_pipeline
tests/
  test_tiling.py     roundtrip reconstruction, coordinate mapping, edge cases
  test_tissue.py     background dropping, tissue fraction, coordinate preservation
  test_inference.py  model shape, pipeline counts, coverage, coordinate mapping
```

## Quick start

```python
import numpy as np
from src import run_pipeline

# A synthetic slide: tissue on the left, empty glass on the right.
slide = np.full((512, 1024, 3), 255, dtype=np.uint8)
slide[:, :512, :] = 40

result = run_pipeline(slide, tile_size=128, overlap=32, min_tissue_fraction=0.5)
print(result["n_tiles"], "tiles ->", result["n_tissue_tiles"], "kept")
print("output shape", result["output"].shape)
print("covered pixels", int(result["coverage"].sum()))
```

You can also use the pieces on their own:

```python
import numpy as np
from src import tile_image, stitch_tiles

img = np.random.default_rng(0).integers(0, 256, (256, 256), dtype=np.uint8)
tiles = tile_image(img, tile_size=64, overlap=16)
recon = stitch_tiles(tiles, img.shape, dtype=img.dtype)
assert np.array_equal(recon, img)  # exact reconstruction
```

## Tests

```
python -m pytest tests/ -q
```

The suite checks the properties that matter for a tiling pipeline rather than
fixed output numbers:

- Tiling then stitching reconstructs the original image exactly, for grayscale,
  color, and float inputs, with and without overlap, and when the image size is
  not a multiple of the stride.
- Tile coordinates map back to the correct source region, the grid is row major,
  and the first and last tiles anchor to the image corners.
- Background filtering drops empty tiles, keeps tissue tiles, and the kept tiles
  retain coordinates that still point at tissue in the source.
- The pipeline reports correct tile counts, marks coverage only where tissue was
  found, and places each tile output at the right canvas location.

This run produced 39 passing tests.

## Notes

The model is a stand in chosen to make the pipeline's geometry testable. The
value of the repo is the tiling and stitching contract: cover the image fully,
track every coordinate, and reconstruct without holes or drift. Replace
`MeanIntensityModel` with a trained segmentation network and the rest stays the
same.
