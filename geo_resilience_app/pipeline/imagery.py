"""
pipeline/imagery.py

Handles acquisition (or, in absence of a live tile/STAC provider, deterministic
simulation) of remote sensing imagery for a user-specified bounding box.

In a production deployment this module would be swapped to call a real
provider (Sentinel-2 via STAC/Planetary Computer, Maxar, Mapbox Satellite,
etc.) using `rasterio` to open the resulting COG/GeoTIFF. The simulation
path is kept deterministic (seeded) so that UI development and pipeline
testing do not require network access or API keys.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from PIL import Image

from config import (
    TILE_SIZE_PX,
    OCCLUSION_SIMULATION_RATIO,
    RANDOM_SEED,
    SAMPLE_IMAGE_PATH,
)


@dataclass
class AOIImagery:
    """Container for a fetched/simulated AOI raster and its georeferencing."""
    image: np.ndarray          # H x W x 3 uint8 RGB
    occluded_image: np.ndarray  # H x W x 3 uint8 RGB with synthetic occlusion (cloud/shadow/canopy)
    bbox: tuple                # (min_lat, min_lon, max_lat, max_lon)
    transform: dict             # affine transform parameters (pixel -> geographic)


def _affine_from_bbox(bbox: tuple, width_px: int, height_px: int) -> dict:
    """Builds a simple affine transform dict mapping pixel coords to lat/lon."""
    min_lat, min_lon, max_lat, max_lon = bbox
    px_size_x = (max_lon - min_lon) / width_px
    px_size_y = (max_lat - min_lat) / height_px
    return {
        "origin_lon": min_lon,
        "origin_lat": max_lat,
        "px_size_x": px_size_x,
        "px_size_y": -px_size_y,  # raster rows increase downward => latitude decreases
    }


def pixel_to_geo(row: int, col: int, transform: dict) -> tuple:
    """Converts a (row, col) pixel coordinate into (lat, lon) using the AOI transform."""
    lon = transform["origin_lon"] + col * transform["px_size_x"]
    lat = transform["origin_lat"] + row * transform["px_size_y"]
    return lat, lon


def load_sample_aoi_imagery(bbox: tuple, image_path: str = SAMPLE_IMAGE_PATH) -> AOIImagery:
    """Loads the fixed satellite sample while preserving the selected AOI transform."""
    min_lat, min_lon, max_lat, max_lon = bbox
    if min_lat >= max_lat or min_lon >= max_lon:
        raise ValueError("Invalid bounding box: min values must be less than max values.")

    with Image.open(image_path) as src:
        image = np.asarray(src.convert("RGB"), dtype=np.uint8)

    h, w = image.shape[:2]
    transform = _affine_from_bbox(bbox, w, h)
    return AOIImagery(
        image=image,
        occluded_image=image.copy(),
        bbox=bbox,
        transform=transform,
    )


def fetch_or_simulate_imagery(bbox: tuple, tile_size_px: int = TILE_SIZE_PX) -> AOIImagery:
    """
    Acquires RGB imagery covering `bbox = (min_lat, min_lon, max_lat, max_lon)`.

    PRODUCTION PATH (commented):
        - Query a STAC API (e.g. Microsoft Planetary Computer) for Sentinel-2
          L2A scenes intersecting `bbox`.
        - Use `rasterio.windows.from_bounds` + `rasterio.open(...).read()` to
          clip the scene to the AOI.
        - Mosaic/reproject with `rasterio.warp.reproject` to a common CRS (EPSG:4326).

    SIMULATION PATH (active):
        - Deterministically synthesizes a street-grid-like RGB raster plus a
          procedurally generated occlusion mask (clouds/shadows/tree canopy)
          so the full pipeline (segmentation -> healing -> graph -> stress
          test) is exercisable end-to-end without external data dependencies.
    """
    min_lat, min_lon, max_lat, max_lon = bbox
    if min_lat >= max_lat or min_lon >= max_lon:
        raise ValueError("Invalid bounding box: min values must be less than max values.")

    rng = np.random.default_rng(seed=RANDOM_SEED)
    h = w = tile_size_px

    # --- Base terrain/urban fabric texture -----------------------------------
    base = rng.integers(60, 100, size=(h, w, 3), dtype=np.uint8)
    noise = rng.normal(0, 8, size=(h, w, 3))
    image = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # --- Synthetic road network (grid + diagonals) ----------------------------
    grid_spacing = max(18, w // 10)
    road_color = np.array([180, 178, 172], dtype=np.uint8)
    road_width = 3

    for y in range(grid_spacing, h, grid_spacing):
        jitter = int(rng.integers(-2, 2))
        y0, y1 = max(0, y - road_width + jitter), min(h, y + road_width + jitter)
        image[y0:y1, :, :] = road_color

    for x in range(grid_spacing, w, grid_spacing):
        jitter = int(rng.integers(-2, 2))
        x0, x1 = max(0, x - road_width + jitter), min(w, x + road_width + jitter)
        image[:, x0:x1, :] = road_color

    # a couple of diagonal arterials to create irregular topology
    for k in range(2):
        offset = int(rng.integers(0, w))
        for t in range(max(h, w)):
            yy = t
            xx = (t + offset) % w
            if 0 <= yy < h and 0 <= xx < w:
                y0, y1 = max(0, yy - 2), min(h, yy + 2)
                x0, x1 = max(0, xx - 2), min(w, xx + 2)
                image[y0:y1, x0:x1, :] = road_color

    # --- Synthetic occlusion (clouds, shadows, canopy) ------------------------
    occluded_image = image.copy()
    n_blobs = max(3, int((h * w) * OCCLUSION_SIMULATION_RATIO / 4000))
    for _ in range(n_blobs):
        cy, cx = rng.integers(0, h), rng.integers(0, w)
        radius = int(rng.integers(8, 28))
        yy, xx = np.ogrid[:h, :w]
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2
        occlusion_color = rng.choice(
            [np.array([235, 235, 240], dtype=np.uint8),   # cloud
             np.array([40, 45, 35], dtype=np.uint8)]       # shadow / canopy
        )
        occluded_image[mask] = occlusion_color

    transform = _affine_from_bbox(bbox, w, h)

    return AOIImagery(
        image=image,
        occluded_image=occluded_image,
        bbox=bbox,
        transform=transform,
    )
