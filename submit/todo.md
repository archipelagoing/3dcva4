# Homework 4 TODO

## Goal

Implement RGB-D 3D reconstruction and surface-normal estimation:

1. Detect and match image features.
2. Convert RGB-D pixels into 3D points.
3. Estimate the relative camera poses.
4. Fuse three views into one colored point cloud.
5. Create an RGB normal map from a depth image.

## Recommended order

### 1. Set up the project

- [x] Choose Python and create the main script, `hw4.py`.
- [x] Add loaders for the RGB and depth images from `hw4_data/problem1` and `hw4_data/problem2`.
- [x] Add checks for image dimensions, data types, and depth ranges.
- [x] Add the provided camera matrix:

  ```text
  K = [[525.0, 0.0, 319.5],
       [0.0, 525.0, 239.5],
       [0.0, 0.0, 1.0]]
  ```

- [x] Treat depth value 0 as unknown and ignore it.
- [x] Document and enforce the requirement to ignore pixels when a filter extends outside the image.

### 2. Problem 1, Part 1: Harris corners

For each of the three RGB images:

- [x] Convert the image to grayscale.
- [x] Compute horizontal and vertical derivatives with `[-1, 0, 1]` and its transpose.
- [x] Compute `Ix^2`, `Iy^2`, and `IxIy`.
- [x] Smooth those products with the specified 5x5 Gaussian filter.
- [x] Compute the Harris response at each valid pixel.
- [x] Apply order-independent 3x3 non-maximum suppression.
- [x] Keep the 100 strongest corner responses.
- [x] Save corner-overlay images to `submit/harris_corners1.png`, `harris_corners2.png`, and `harris_corners3.png`.

### 3. Problem 1, Part 2: Corners to 3D points

- [x] For every selected corner, read its depth value.
- [x] Discard corners whose depth is zero.
- [x] Convert each remaining pixel `[x, y]` to `[X, Y, Z]` using the depth scale `S = 5000` and `K`.
- [x] Keep the pixel coordinate and 3D point together in `submit/corners3d1.npz`, `corners3d2.npz`, and `corners3d3.npz`.

### 4. Problem 1, Part 3: Corner matching

- [x] Compute the rank transform in a 5x5 window for each RGB image.
- [x] Compare every valid corner in image 2 with every valid corner in image 1.
- [x] Use SAD over 11x11 windows of the rank-transformed images.
- [x] Select the best image-1 match for each image-2 corner.
- [x] Keep the 10 matches with the smallest distances.
- [x] Repeat the process between images 2 and 3.
- [x] Visualize the selected matches before estimating poses.

### 5. Problem 1, Part 4: Pose estimation

- [x] Implement rigid transformation estimation from three non-collinear 3D correspondences.
- [x] Estimate rotation with an SVD procedure.
- [x] Ensure the rotation has determinant `+1`, not `-1`.
- [x] Estimate translation.
- [x] Implement RANSAC for image 2 versus image 1.
- [x] Implement RANSAC for image 2 versus image 3.
- [x] Record the resulting `(R1, t1)` and `(R3, t3)` in `pose2to1.npz` and `pose2to3.npz`.
- [x] Save inlier masks and transformation errors for checking.

### 6. Problem 1, Part 5: Point-cloud fusion

- [x] Convert every valid-depth pixel in all three images into a colored 3D point.
- [x] Transform image-1 points into image-2 coordinates using `(R1, t1)`.
- [x] Transform image-3 points into image-2 coordinates using `(R3, t3)`.
- [x] Leave image-2 points in their original coordinate system.
- [x] Write all points and RGB colors to `submit/fused_point_cloud.ply`.
- [ ] Open the `.ply` file in a point-cloud viewer and verify that the views align.

### 7. Problem 2: Normal mapping

- [ ] Convert every nonzero-depth pixel in `problem2` into a 3D point.
- [ ] For each valid point, collect valid 3D points in its 7x7 image neighborhood.
- [ ] Fit a plane using at least three non-collinear points, preferably with SVD.
- [ ] Use the plane normal as the point normal.
- [ ] Apply the assignment's normal-direction sign correction.
- [ ] Map the normal components to RGB values in `[0, 255]`.
- [ ] Set zero-depth pixels to `[0, 0, 0]`.
- [ ] Save the result as an RGB PNG and inspect it visually.

## Expected submission contents

Place the final files in `submit/`. Unless your course instructor specifies a different naming convention, include:

- [ ] Source code for both problems.
- [ ] A README or short report explaining how to run the code.
- [ ] The fused colored point cloud as a `.ply` file.
- [ ] The normal-map output as an RGB `.png` file.
- [ ] Any required result images, plots, or match visualizations.
- [ ] A short report containing parameter choices, RANSAC results, and representative outputs.
- [ ] Only necessary files; do not include virtual environments, caches, or large temporary files.

## Final checks before submitting

- [ ] Run the complete pipeline from a clean start.
- [ ] Confirm that all expected output files are actually inside `submit/`.
- [ ] Confirm that the `.ply` opens and contains both geometry and colors.
- [ ] Confirm that the normal map has the correct image dimensions and RGB format.
- [ ] Confirm that zero-depth pixels were discarded or rendered black as required.
- [ ] Confirm that the code does not depend on absolute paths from your computer.
- [ ] Check the course submission instructions for required filenames, report format, and packaging rules.
