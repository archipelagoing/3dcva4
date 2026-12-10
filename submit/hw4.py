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


###############################################################################
# Problem 1 — Setup: load RGB-D images and calibration data
###############################################################################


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


###############################################################################
# Problem 1 — Part 2: convert a depth pixel to a 3D camera-coordinate point
###############################################################################


def depth_to_point(x: int, y: int, depth_value: float) -> np.ndarray | None:
    """Convert one depth pixel to camera-coordinate 3D, or None if unknown."""
    if depth_value == 0:
        return None

    z = float(depth_value) / DEPTH_SCALE
    pixel = np.array([float(x), float(y), 1.0], dtype=np.float64)
    return z * np.linalg.solve(CAMERA_MATRIX, pixel)


###############################################################################
# Problem 1 — Part 1: Harris corner detection
# Grayscale conversion, image derivatives, Gaussian smoothing, Harris response,
# non-maximum suppression, and selection of the 100 strongest corners.
###############################################################################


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


###############################################################################
# Problem 1 — Part 2: convert selected corners to 3D points
# Read each corner's depth, discard zero-depth corners, and preserve the pixel
# coordinate together with its corresponding 3D point.
###############################################################################


def corners_to_3d(corners: np.ndarray, depth: np.ndarray):
    """Attach valid depth and camera-coordinate 3D points to image corners.

    Returns an array with columns [x, y, depth_value, X, Y, Z].
    Corners with unknown depth (exactly zero) are discarded.
    """
    points = []
    height, width = depth.shape[:2]
    for x_value, y_value, _ in corners:
        x, y = int(round(x_value)), int(round(y_value))
        if not (0 <= x < width and 0 <= y < height):
            continue

        depth_value = float(depth[y, x])
        point = depth_to_point(x, y, depth_value)
        if point is not None:
            points.append([x, y, depth_value, *point])

    if not points:
        return np.empty((0, 6), dtype=np.float64)
    return np.asarray(points, dtype=np.float64)


def run_corner_3d_stage():
    """Detect corners, convert valid ones to 3D, and save the associations."""
    for index, (rgb, depth) in enumerate(load_problem1(), start=1):
        corners, _ = harris_corners(rgb)
        corners_3d = corners_to_3d(corners, depth)
        output_path = PROJECT_DIR / "submit" / f"corners{index}_3d.npz"
        np.savez_compressed(
            output_path,
            # Pixel coordinates are columns 0:2; 3D points are columns 3:6.
            pixel_coordinates=corners_3d[:, :2],
            depth_values=corners_3d[:, 2],
            points_3d=corners_3d[:, 3:6],
        )
        print(
            f"view {index}: {len(corners)} corners, "
            f"{len(corners_3d)} with valid depth -> {output_path}"
        )


###############################################################################
# Problem 1 — Part 3: rank transform and corner matching
###############################################################################


def rank_transform(gray: np.ndarray, window_size: int = 5) -> np.ndarray:
    """Compute the rank of each pixel within its window.

    The rank is the number of neighboring intensities strictly smaller than
    the center intensity. Pixels without a complete window are left as zero.
    """
    radius = window_size // 2
    image = gray.astype(np.float64)
    result = np.zeros(image.shape, dtype=np.uint8)
    for y in range(radius, image.shape[0] - radius):
        for x in range(radius, image.shape[1] - radius):
            window = image[y - radius : y + radius + 1, x - radius : x + radius + 1]
            center = image[y, x]
            result[y, x] = np.count_nonzero(window < center)
    return result


def _valid_patch_corner(corner, shape, radius):
    x, y = int(corner[0]), int(corner[1])
    height, width = shape[:2]
    return radius <= x < width - radius and radius <= y < height - radius


def _patch(image: np.ndarray, corner, radius: int):
    x, y = int(corner[0]), int(corner[1])
    return image[y - radius : y + radius + 1, x - radius : x + radius + 1]


def match_corners(rank_a, corners_a, rank_b, corners_b, top_k=10):
    """Match every corner in A to its closest corner in B using SAD.

    Returns rows [A corner index, B corner index, SAD distance], sorted by
    distance, with only the best top_k global matches retained.
    """
    radius = 5  # 11x11 matching window
    valid_a = [i for i, c in enumerate(corners_a) if _valid_patch_corner(c, rank_a.shape, radius)]
    valid_b = [i for i, c in enumerate(corners_b) if _valid_patch_corner(c, rank_b.shape, radius)]
    matches = []

    for index_a in valid_a:
        patch_a = _patch(rank_a, corners_a[index_a], radius).astype(np.int16)
        best_index_b, best_distance = None, None
        for index_b in valid_b:
            patch_b = _patch(rank_b, corners_b[index_b], radius).astype(np.int16)
            distance = int(np.abs(patch_a - patch_b).sum())
            if best_distance is None or distance < best_distance:
                best_index_b, best_distance = index_b, distance
        if best_index_b is not None:
            matches.append([index_a, best_index_b, best_distance])

    matches.sort(key=lambda row: row[2])
    return np.asarray(matches[:top_k], dtype=np.int64)


def save_match_visualization(rgb_a, corners_a, rgb_b, corners_b, matches, output_path):
    """Save two images side by side with matching corners connected."""
    height = max(rgb_a.shape[0], rgb_b.shape[0])
    canvas = np.zeros((height, rgb_a.shape[1] + rgb_b.shape[1], 3), dtype=np.uint8)
    canvas[: rgb_a.shape[0], : rgb_a.shape[1]] = rgb_a
    canvas[: rgb_b.shape[0], rgb_a.shape[1] :] = rgb_b

    for index_a, index_b, _ in matches:
        xa, ya = map(int, corners_a[index_a][:2])
        xb, yb = map(int, corners_b[index_b][:2])
        point_a = (xa, ya)
        point_b = (xb + rgb_a.shape[1], yb)
        cv2.circle(canvas, point_a, 5, (0, 0, 255), 1)
        cv2.circle(canvas, point_b, 5, (0, 0, 255), 1)
        cv2.line(canvas, point_a, point_b, (0, 255, 0), 1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)


def run_matching_stage():
    """Match image-2 corners against image 1 and image 3 corners."""
    views = load_problem1()
    valid_corners = []
    rank_images = []
    for rgb, depth in views:
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        all_corners, _ = harris_corners(rgb)
        corner_data = corners_to_3d(all_corners, depth)
        valid_corners.append(corner_data[:, :2])
        rank_images.append(rank_transform(gray, 5))

    for target_index in (0, 2):
        matches = match_corners(
            rank_images[1], valid_corners[1],
            rank_images[target_index], valid_corners[target_index],
            top_k=10,
        )
        suffix = target_index + 1
        np.savez_compressed(
            PROJECT_DIR / "submit" / f"matches_2_{suffix}.npz",
            matches=matches,
            source_pixels=valid_corners[1][matches[:, 0]] if len(matches) else np.empty((0, 2)),
            target_pixels=valid_corners[target_index][matches[:, 1]] if len(matches) else np.empty((0, 2)),
        )
        save_match_visualization(
            views[1][0], valid_corners[1], views[target_index][0],
            valid_corners[target_index], matches,
            PROJECT_DIR / "submit" / f"matches_2_{suffix}.png",
        )
        print(f"image 2 -> image {suffix}: selected {len(matches)} matches")


###############################################################################
# Problem 1 — Part 4: pose estimation
# Estimate the rigid transform with SVD, then use RANSAC to reject incorrect
# putative matches between image 2 and images 1 and 3.
###############################################################################


def estimate_rigid_transform(source_points, target_points):
    """Estimate R,t such that source = R @ target + t from 3+ pairs.

    The point order follows the assignment: source points are in image 2 and
    target points are in image 1 or image 3.
    """
    source = np.asarray(source_points, dtype=np.float64)
    target = np.asarray(target_points, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("source_points and target_points must both have shape (N, 3)")
    if len(source) < 3:
        raise ValueError("At least three point correspondences are required")

    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    source_centered = source - source_center
    target_centered = target - target_center

    # This covariance maps target coordinates to source coordinates.
    covariance = target_centered.T @ source_centered
    U, _, Vt = np.linalg.svd(covariance)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = source_center - R @ target_center
    return R, t


def ransac_pose(source_points, target_points, iterations=1000, threshold=0.05, seed=0):
    """Robustly estimate source = R @ target + t and return diagnostics."""
    source = np.asarray(source_points, dtype=np.float64)
    target = np.asarray(target_points, dtype=np.float64)
    if len(source) != len(target) or len(source) < 3:
        raise ValueError("RANSAC needs at least three paired 3D points")

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iterations):
        sample_indices = rng.choice(len(source), size=3, replace=False)
        sample_source = source[sample_indices]
        sample_target = target[sample_indices]

        # Reject collinear or nearly-collinear samples.
        if np.linalg.norm(np.cross(sample_target[1] - sample_target[0],
                                   sample_target[2] - sample_target[0])) < 1e-8:
            continue
        try:
            R, t = estimate_rigid_transform(sample_source, sample_target)
        except np.linalg.LinAlgError:
            continue

        predicted = (R @ target.T).T + t
        errors = np.linalg.norm(predicted - source, axis=1)
        inliers = errors <= threshold
        score = (int(inliers.sum()), -float(errors[inliers].mean()) if inliers.any() else -np.inf)
        if best is None or score > best["score"]:
            best = {"score": score, "inliers": inliers, "errors": errors, "R": R, "t": t}

    if best is None or best["inliers"].sum() < 3:
        raise RuntimeError("RANSAC could not find three consistent inliers")

    # Refit using every inlier from the best hypothesis.
    inliers = best["inliers"]
    R, t = estimate_rigid_transform(source[inliers], target[inliers])
    predicted = (R @ target.T).T + t
    errors = np.linalg.norm(predicted - source, axis=1)
    inliers = errors <= threshold
    return R, t, inliers, errors


def run_pose_stage():
    """Estimate and save poses transforming views 1 and 3 into view 2."""
    views = load_problem1()
    valid_3d = []
    for rgb, depth in views:
        all_corners, _ = harris_corners(rgb)
        valid_3d.append(corners_to_3d(all_corners, depth)[:, 3:6])

    results = {}
    for target_index in (0, 2):
        suffix = target_index + 1
        match_file = PROJECT_DIR / "submit" / f"matches_2_{suffix}.npz"
        match_data = np.load(match_file)
        matches = match_data["matches"]
        source_points = valid_3d[1][matches[:, 0]]
        target_points = valid_3d[target_index][matches[:, 1]]
        R, t, inliers, errors = ransac_pose(
            source_points, target_points, iterations=2000, threshold=0.05, seed=suffix
        )
        output_file = PROJECT_DIR / "submit" / f"pose_2_{suffix}.npz"
        np.savez_compressed(
            output_file, R=R, t=t, inliers=inliers, errors=errors,
            threshold=np.array(0.05),
        )
        results[suffix] = (R, t)
        print(
            f"image 2 <- image {suffix}: {int(inliers.sum())}/{len(inliers)} inliers, "
            f"mean inlier error={errors[inliers].mean():.6f} m -> {output_file}"
        )
    return results


###############################################################################
# Problem 1 — Part 5: Finis Coronat Opus (point-cloud fusion)
###############################################################################


def image_to_colored_points(rgb: np.ndarray, depth: np.ndarray):
    """Convert every nonzero-depth pixel into a 3D point and RGB color."""
    ys, xs = np.nonzero(depth != 0)
    depth_values = depth[ys, xs].astype(np.float64) / DEPTH_SCALE
    pixels = np.column_stack((xs, ys, np.ones_like(xs))).astype(np.float64)
    points = (np.linalg.solve(CAMERA_MATRIX, pixels.T) * depth_values).T

    # OpenCV loads BGR; PLY colors are written in RGB order.
    colors = rgb[ys, xs][:, ::-1].astype(np.uint8)
    return points, colors


def write_colored_ply(output_path: Path, points: np.ndarray, colors: np.ndarray):
    """Write XYZ points and RGB colors in an ASCII PLY file."""
    if points.shape != (len(colors), 3):
        raise ValueError("points and colors must contain matching Nx3 data")
    with output_path.open("w", encoding="utf-8") as ply:
        ply.write("ply\nformat ascii 1.0\n")
        ply.write(f"element vertex {len(points)}\n")
        ply.write("property float x\nproperty float y\nproperty float z\n")
        ply.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        ply.write("end_header\n")
        for point, color in zip(points, colors):
            ply.write(
                f"{point[0]:.8f} {point[1]:.8f} {point[2]:.8f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


def run_fusion_stage():
    """Fuse all three colored point clouds in image-2 coordinates."""
    views = load_problem1()
    pose1 = np.load(PROJECT_DIR / "submit" / "pose_2_1.npz")
    pose3 = np.load(PROJECT_DIR / "submit" / "pose_2_3.npz")

    all_points = []
    all_colors = []
    for index, (rgb, depth) in enumerate(views, start=1):
        points, colors = image_to_colored_points(rgb, depth)
        if index == 1:
            points = (pose1["R"] @ points.T).T + pose1["t"]
        elif index == 3:
            points = (pose3["R"] @ points.T).T + pose3["t"]
        all_points.append(points)
        all_colors.append(colors)
        print(f"view {index}: added {len(points)} colored 3D points")

    points = np.vstack(all_points)
    colors = np.vstack(all_colors)
    output_path = PROJECT_DIR / "submit" / "pointcloud.ply"
    write_colored_ply(output_path, points, colors)
    print(f"fused point cloud: {len(points)} points -> {output_path}")


###############################################################################
# Problem 2: normal mapping
# Convert the depth image to 3D points and estimate surface normals from local
# 7x7 neighborhoods.
###############################################################################


def depth_image_to_points(depth: np.ndarray):
    """Convert a depth image to an HxWx3 array; unknown pixels become NaN."""
    height, width = depth.shape
    ys, xs = np.indices((height, width), dtype=np.float64)
    valid = depth != 0
    pixels = np.stack((xs[valid], ys[valid], np.ones(valid.sum())), axis=0)
    depths = depth[valid].astype(np.float64) / DEPTH_SCALE
    points = (np.linalg.solve(CAMERA_MATRIX, pixels) * depths).T

    result = np.full((height, width, 3), np.nan, dtype=np.float64)
    result[valid] = points
    return result, valid


def estimate_normal(points: np.ndarray):
    """Estimate a plane normal with SVD, or return None if points are invalid."""
    if len(points) < 3:
        return None
    centroid = points.mean(axis=0)
    centered = points - centroid
    if np.linalg.matrix_rank(centered, tol=1e-8) < 2:
        return None

    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    norm = np.linalg.norm(normal)
    if norm == 0:
        return None
    normal = normal / norm

    # Plane equation is n dot X + d = 0. Match the assignment's rule by
    # flipping the normal when the distance coefficient d is negative.
    plane_constant = -float(normal @ centroid)
    if plane_constant < 0:
        normal = -normal
    return normal


def create_normal_map(depth: np.ndarray):
    """Create an RGB normal map using valid 7x7 depth neighborhoods."""
    points, valid = depth_image_to_points(depth)
    height, width = depth.shape
    normal_map = np.zeros((height, width, 3), dtype=np.uint8)
    radius = 3

    for y in range(radius, height - radius):
        for x in range(radius, width - radius):
            if not valid[y, x]:
                continue
            neighborhood = points[y - radius : y + radius + 1, x - radius : x + radius + 1]
            neighborhood_valid = neighborhood[~np.isnan(neighborhood).any(axis=2)]
            normal = estimate_normal(neighborhood_valid)
            if normal is not None:
                encoded = (normal / (2.0 * np.linalg.norm(normal)) + 0.5) * 255.0
                normal_map[y, x] = np.clip(encoded, 0, 255).astype(np.uint8)
    return normal_map


def run_normal_mapping_stage():
    """Compute and save the problem-2 RGB normal map."""
    _, depth = load_problem2()
    normal_map_rgb = create_normal_map(depth)
    output_path = PROJECT_DIR / "submit" / "normalmap.png"
    # OpenCV writes channels in BGR order, while normal_map_rgb is RGB.
    if not cv2.imwrite(str(output_path), normal_map_rgb[:, :, ::-1]):
        raise IOError(f"Could not write normal map: {output_path}")
    print(f"normal map -> {output_path}")


def run_harris_stage():
    """Detect and save the 100 strongest corners for each problem-1 view."""
    for index, (rgb, _) in enumerate(load_problem1(), start=1):
        corners, _ = harris_corners(rgb)
        output_path = PROJECT_DIR / "submit" / f"harris{index}.png"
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
    run_corner_3d_stage()
    run_matching_stage()
    run_pose_stage()
    run_fusion_stage()
    run_normal_mapping_stage()
