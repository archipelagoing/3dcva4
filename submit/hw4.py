"""Homework 4 setup and data-loading utilities.

This file currently implements the project setup step. Later homework parts
can be added below these utilities.
"""

from pathlib import Path

import cv2
import numpy as np


# Resolve paths relative to the project root so this script can live in
# submit/ without depending on the directory from which it is launched.
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "hw4_data"

CAMERA_MATRIX = np.array(
    [
        [525.0, 0.0, 319.5],
        [0.0, 525.0, 239.5],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
DEPTH_SCALE = 5000.0

# The separable 5x5 Gaussian kernel specified in the assignment.
GAUSSIAN_5X5 = np.outer(
    np.array([1, 4, 6, 4, 1], dtype=np.float64),
    np.array([1, 4, 6, 4, 1], dtype=np.float64),
) / 256.0
HARRIS_K = 0.04


def load_image_pair(problem_dir: Path, rgb_name: str, depth_name: str):
    """Load one RGB/depth pair and fail clearly if a file is missing."""
    rgb_path = problem_dir / rgb_name
    depth_path = problem_dir / depth_name

    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)

    if rgb is None:
        raise FileNotFoundError(f"Could not load RGB image: {rgb_path}")
    if depth is None:
        raise FileNotFoundError(f"Could not load depth image: {depth_path}")
    if rgb.shape[:2] != depth.shape[:2]:
        raise ValueError(
            f"RGB/depth dimensions do not match: {rgb.shape[:2]} vs {depth.shape[:2]}"
        )

    return rgb, depth


def load_problem1():
    """Load the three RGB-D views used for point-cloud fusion."""
    problem_dir = DATA_DIR / "problem1"
    views = []
    for index in (1, 2, 3):
        views.append(
            load_image_pair(problem_dir, f"rgb{index}.png", f"depth{index}.png")
        )
    return views


def load_problem2():
    """Load the RGB-D pair used for normal mapping."""
    return load_image_pair(DATA_DIR / "problem2", "rgbn.png", "depthn.png")


def depth_to_point(x: int, y: int, depth_value: float) -> np.ndarray | None:
    """Convert one depth pixel to camera-coordinate 3D, or None if unknown."""
    if depth_value == 0:
        return None

    z = float(depth_value) / DEPTH_SCALE
    pixel = np.array([float(x), float(y), 1.0], dtype=np.float64)
    return z * np.linalg.solve(CAMERA_MATRIX, pixel)


def harris_corners(rgb: np.ndarray, max_corners: int = 100):
    """Return the strongest Harris corners as (x, y, response).

    Border pixels are excluded wherever a derivative, 5x5 smoothing window,
    or 3x3 suppression window would extend outside the image.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).astype(np.float64)

    # The assignment's derivative kernels. filter2D uses correlation; the
    # sign is immaterial for the squared products, and IxIy is consistent.
    dx = np.array([[-1.0, 0.0, 1.0]], dtype=np.float64)
    dy = dx.T
    ix = cv2.filter2D(gray, cv2.CV_64F, dx, borderType=cv2.BORDER_CONSTANT)
    iy = cv2.filter2D(gray, cv2.CV_64F, dy, borderType=cv2.BORDER_CONSTANT)

    ix2 = cv2.filter2D(ix * ix, cv2.CV_64F, GAUSSIAN_5X5)
    iy2 = cv2.filter2D(iy * iy, cv2.CV_64F, GAUSSIAN_5X5)
    ixiy = cv2.filter2D(ix * iy, cv2.CV_64F, GAUSSIAN_5X5)

    determinant = ix2 * iy2 - ixiy * ixiy
    trace = ix2 + iy2
    response = determinant - HARRIS_K * trace * trace

    # A pixel is retained only if it equals the maximum in its complete 3x3
    # neighborhood. This is order-independent and keeps plateau maxima.
    neighborhood_max = cv2.dilate(response, np.ones((3, 3), np.uint8))
    candidates = response == neighborhood_max

    # Exclude all pixels affected by any required filter window.
    candidates[:2, :] = False
    candidates[-2:, :] = False
    candidates[:, :2] = False
    candidates[:, -2:] = False
    candidates &= np.isfinite(response)

    ys, xs = np.nonzero(candidates)
    if len(xs) == 0:
        return np.empty((0, 3), dtype=np.float64), response

    values = response[ys, xs]
    order = np.argsort(values)[::-1][:max_corners]
    corners = np.column_stack((xs[order], ys[order], values[order])).astype(np.float64)
    return corners, response


def save_corner_overlay(rgb: np.ndarray, corners: np.ndarray, output_path: Path):
    """Save an image with selected corners marked in red."""
    overlay = rgb.copy()
    for x, y, _ in corners:
        cv2.circle(overlay, (int(x), int(y)), 4, (0, 0, 255), 1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), overlay):
        raise IOError(f"Could not write corner overlay: {output_path}")


def run_harris_stage():
    """Detect and save the 100 strongest corners for each problem-1 view."""
    for index, (rgb, _) in enumerate(load_problem1(), start=1):
        corners, _ = harris_corners(rgb)
        output_path = PROJECT_DIR / "submit" / f"harris_corners{index}.png"
        save_corner_overlay(rgb, corners, output_path)
        print(f"view {index}: selected {len(corners)} corners -> {output_path}")


def print_data_checks():
    """Print the setup checks required before implementing later parts."""
    views = load_problem1()
    normal_rgb, normal_depth = load_problem2()

    print(f"Camera matrix:\n{CAMERA_MATRIX}")
    print(f"Depth scale: {DEPTH_SCALE}")

    for index, (rgb, depth) in enumerate(views, start=1):
        valid = depth[depth != 0]
        print(
            f"problem1 view {index}: "
            f"RGB shape={rgb.shape}, dtype={rgb.dtype}; "
            f"depth shape={depth.shape}, dtype={depth.dtype}; "
            f"depth range={valid.min() if valid.size else 'none'}.."
            f"{valid.max() if valid.size else 'none'}; "
            f"zero-depth pixels={np.count_nonzero(depth == 0)}"
        )

    valid = normal_depth[normal_depth != 0]
    print(
        f"problem2: RGB shape={normal_rgb.shape}, dtype={normal_rgb.dtype}; "
        f"depth shape={normal_depth.shape}, dtype={normal_depth.dtype}; "
        f"depth range={valid.min() if valid.size else 'none'}.."
        f"{valid.max() if valid.size else 'none'}; "
        f"zero-depth pixels={np.count_nonzero(normal_depth == 0)}"
    )
    print("Unknown depth values are exactly 0 and will be ignored.")
    print("Neighborhood-based filters must skip pixels whose windows leave the image.")


if __name__ == "__main__":
    print_data_checks()
    run_harris_stage()
