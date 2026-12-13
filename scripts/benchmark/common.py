"""Shared helpers for the benchmark scripts.

Trained models are rendered with a circular cone-beam geometry around the
origin. The defaults below are the geometry used in the paper.
"""

import math
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

VARIANTS = {
    0: "baseline",
    1: "no-depsort",
    2: "coalesced-dupkeys",
    3: "accutile",
}
VARIANT_LABELS = {
    0: "Baseline (R²-Gaussian)",
    1: "+ Depth-sort removal",
    2: "+ Coalesced duplicateWithKeys",
    3: "+ AccuTile culling",
}

DEFAULT_ANGLES = [0, 30, 45, 60, 90, 120, 135, 150, 180]
DEFAULT_SIZE = 1024
DEFAULT_SDD = 7.0
DEFAULT_SOD = 5.0
DEFAULT_DETECTOR_SIZE = 4.0

# Kernel groups of the rasterisation pipeline, in pipeline order. Each group is
# matched against the demangled kernel name reported by Nsight Compute.
KERNEL_GROUPS = {
    "preprocess": re.compile(r"preprocessCUDA"),
    "InclusiveSum": re.compile(r"DeviceScan(Init)?Kernel"),
    "duplicateWithKeys": re.compile(r"duplicateWithKeys"),
    "RadixSort": re.compile(r"DeviceRadixSort"),
    "identifyTileRanges": re.compile(r"identifyTileRanges"),
    "render": re.compile(r"renderCUDA"),
}
KERNEL_FILTER = "regex:" + "|".join(p.pattern for p in KERNEL_GROUPS.values())


def kernel_group(name: str) -> str | None:
    for group, pattern in KERNEL_GROUPS.items():
        if pattern.search(name):
            return group
    return None


@dataclass
class Scene:
    name: str
    path: Path


def parse_scene(arg: str) -> Scene:
    """Parse a `[NAME=]PATH` command-line argument into a scene.

    PATH is an R²-Gaussian model directory or a `point_cloud.pickle` file. If
    NAME is omitted, it is derived from PATH.
    """
    name, sep, path = arg.partition("=")
    if not sep:
        name, path = "", arg
    p = Path(path).expanduser()
    if not name:
        if p.name == "point_cloud.pickle":
            name = p.parents[2].name
        elif p.suffix == ".pickle":
            name = p.stem
        else:
            name = p.name
    return Scene(name=name, path=p)


def find_checkpoint(path: Path) -> Path:
    """Resolve a model directory to its latest `point_cloud.pickle`."""
    if path.is_file():
        return path
    pickles = sorted(
        path.glob("point_cloud/iteration_*/point_cloud.pickle"),
        key=lambda p: int(p.parent.name.split("_")[-1]),
    )
    if not pickles:
        raise FileNotFoundError(f"No point_cloud/iteration_*/point_cloud.pickle under {path}")
    return pickles[-1]


def load_gaussians(path: Path) -> dict[str, np.ndarray]:
    """Load activated Gaussian parameters as float32 arrays.

    Returns positions (N, 3), densities (N, 1), scales (N, 3) and rotations
    (N, 4, normalised quaternions in w, x, y, z order).
    """
    return _load_checkpoint(find_checkpoint(Path(path)))


def _load_checkpoint(path: Path) -> dict[str, np.ndarray]:
    # Applies the same activations as r2_gaussian.gaussian.GaussianModel.
    with open(path, "rb") as f:
        data = pickle.load(f)

    def softplus(x):
        return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    scale_min, scale_max = data["scale_bound"]
    rotations = data["rotation"].astype(np.float32)
    rotations /= np.maximum(np.linalg.norm(rotations, axis=1, keepdims=True), 1e-12)
    scales = sigmoid(data["scale"].astype(np.float32)) * (scale_max - scale_min) + scale_min
    return {
        "positions": data["xyz"].astype(np.float32),
        "densities": softplus(data["density"].astype(np.float32)).astype(np.float32),
        "scales": scales.astype(np.float32),
        "rotations": rotations,
    }


def _look_at_lh(eye: np.ndarray, center: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = center - eye
    f = f / np.linalg.norm(f)
    s = np.cross(up, f)
    s = s / np.linalg.norm(s)
    u = np.cross(f, s)
    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3] = s, u, f
    m[0, 3], m[1, 3], m[2, 3] = -np.dot(s, eye), -np.dot(u, eye), -np.dot(f, eye)
    return m


def _perspective_lh_zo(fovy: float, aspect: float, near: float, far: float) -> np.ndarray:
    tan_half_fov = math.tan(fovy / 2.0)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = 1.0 / (aspect * tan_half_fov)
    m[1, 1] = 1.0 / tan_half_fov
    m[2, 2] = far / (far - near)
    m[3, 2] = 1.0
    m[2, 3] = -(far * near) / (far - near)
    return m


@dataclass
class View:
    view_matrix: np.ndarray
    full_projection: np.ndarray
    position: np.ndarray
    tan_fovx: float
    tan_fovy: float


def build_view(angle_deg: float, width: int, height: int, sdd: float, sod: float, detector_size: float) -> View:
    """Cone-beam view orbiting the origin in the XZ plane.

    Matrices are returned in the usual mathematical (row-major) layout. The
    rasteriser expects column-major memory, so pass their transposes.
    """
    angle = math.radians(angle_deg)
    eye = np.array([-sod * math.cos(angle), 0.0, -sod * math.sin(angle)], dtype=np.float32)
    world_to_camera = _look_at_lh(eye, np.zeros(3, np.float32), np.array([0.0, -1.0, 0.0], np.float32))
    camera_to_world = np.linalg.inv(world_to_camera)
    world_to_camera = np.linalg.inv(camera_to_world)

    # The rotation is transposed to match the convention of trained R²-Gaussian models.
    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = world_to_camera[:3, :3].T
    view[:, 3] = world_to_camera[:, 3]

    fovy = 2.0 * math.atan(detector_size / (2.0 * sdd))
    projection = _perspective_lh_zo(fovy, width / height, 0.01, sdd)
    return View(
        view_matrix=view,
        full_projection=(projection @ view).astype(np.float32),
        position=camera_to_world[:3, 3].astype(np.float32),
        tan_fovx=1.0 / float(projection[0, 0]),
        tan_fovy=1.0 / float(projection[1, 1]),
    )


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Min-max normalise a projection to 8 bits."""
    image = image.astype(np.float32)
    lo, hi = image.min(), image.max()
    scale = hi - lo if hi > lo else np.float32(1.0)
    return (np.float32(255.0) * (image - lo) / scale).astype(np.uint8)
