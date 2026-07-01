"""
config.py
Global configuration constants for the Spatial Modeling and Disaster Resilience dashboard.
"""

import os

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, os.pardir))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_WEIGHTS_PATH = os.path.join(MODEL_DIR, "transformer_road_seg.pth")
DATA_DIR = os.path.join(BASE_DIR, "data")

# ----------------------------------------------------------------------------
# Fixed demo sample assets
# ----------------------------------------------------------------------------
SAMPLE_IMAGE_ID = "112348_sat"
SAMPLE_IMAGE_PATH = os.path.join(REPO_ROOT, "image_test", f"{SAMPLE_IMAGE_ID}.jpg")
SAMPLE_PREDICTION_PATH = os.path.join(REPO_ROOT, "predictions", f"{SAMPLE_IMAGE_ID}_pred.png")
SAMPLE_SKELETON_PATH = os.path.join(REPO_ROOT, "skeletons", f"{SAMPLE_IMAGE_ID}_skeleton.png")
SAMPLE_NODE_SKELETON_PATH = os.path.join(
    REPO_ROOT, "skeleton_nodes", f"{SAMPLE_IMAGE_ID}_nodes.png"
)

# ----------------------------------------------------------------------------
# Default bounding box (sample AOI - used to pre-populate sidebar inputs)
# ----------------------------------------------------------------------------
DEFAULT_BBOX = {
    "min_lat": 28.6100,
    "min_lon": 77.2050,
    "max_lat": 28.6400,
    "max_lon": 77.2400,
}

# ----------------------------------------------------------------------------
# Imagery / Tiling
# ----------------------------------------------------------------------------
TILE_SIZE_PX = 256
SIMULATED_RESOLUTION_M_PER_PX = 1.0  # synthetic ground sample distance

# ----------------------------------------------------------------------------
# Segmentation model
# ----------------------------------------------------------------------------
SEGMENTATION_INPUT_CHANNELS = 3
SEGMENTATION_NUM_CLASSES = 1  # binary road / non-road
SEGMENTATION_THRESHOLD = 0.5
OCCLUSION_SIMULATION_RATIO = 0.18  # fraction of pixels synthetically occluded (cloud/shadow/canopy)

# Albumentations-style normalization constants (ImageNet defaults)
NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD = (0.229, 0.224, 0.225)

# ----------------------------------------------------------------------------
# Topological healing
# ----------------------------------------------------------------------------
SKELETONIZE_METHOD = "lee"          # scikit-image skeletonize method
GAP_HEALING_MAX_DIST_PX = 35        # max pixel gap distance to bridge between road stubs
GAP_HEALING_MAX_ANGLE_DEG = 35      # max angular deviation tolerated when bridging stubs
MIN_COMPONENT_LENGTH_PX = 12        # discard spur components shorter than this

# ----------------------------------------------------------------------------
# Graph analytics / stress testing
# ----------------------------------------------------------------------------
GATEKEEPER_TOP_N = 8                # number of top betweenness-centrality nodes surfaced as "Gatekeepers"
DEFAULT_TRAVEL_SPEED_KMPH = 30.0
ABLATION_DETOUR_PENALTY_CAP = 50.0  # cap travel time multiplier when a path is disconnected (treated as near-infinite)
RESILIENCE_INDEX_WEIGHTS = {
    "efficiency_retention": 0.5,
    "connectivity_retention": 0.3,
    "gatekeeper_redundancy": 0.2,
}

# ----------------------------------------------------------------------------
# Map / UI
# ----------------------------------------------------------------------------
APP_TITLE = "Spatial Modeling & Disaster Resilience Dashboard"
MAP_DEFAULT_ZOOM = 15
MAP_TILE_LAYER = "CartoDB positron"
CENTRALITY_COLORMAP = "YlOrRd"
RANDOM_SEED = 42
