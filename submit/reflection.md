# Homework 4 Reflection

## What I did

For Problem 1, I built a point-cloud fusion pipeline using the three RGB-D images. I first loaded the RGB images and depth maps, checked the image information, and used the camera matrix and depth scale to convert pixels into 3D points.

I implemented Harris corner detection by converting each image to grayscale, calculating the image derivatives, smoothing the derivative products, and computing the Harris response. I used non-maximum suppression and kept the 100 strongest corners.

Next, I removed corners with missing depth and converted the remaining corners into 3D points. I used a 5x5 rank transform and 11x11 SAD windows to match corners from image 2 with images 1 and 3.

I then estimated the relative camera poses with SVD and RANSAC. The transformations were used to place the points from images 1 and 3 into the coordinate system of image 2. Finally, I combined the three colored point clouds and saved them as a PLY file.

For Problem 2, I converted the valid depth pixels into 3D points and used the points in each 7x7 neighborhood to fit a plane. I used the plane normal to create an RGB normal map and set pixels with missing depth to black.

## What I learned

I learned how RGB-D images can be used to reconstruct a 3D scene. The RGB image provides color and useful features, while the depth image gives the distance needed to calculate 3D coordinates.

I learned that Harris corner detection is based on how much the image changes in different directions around a pixel. I also learned that the rank transform can make matching more useful because it focuses on the ordering of local intensities instead of only using the original pixel values.

The pose-estimation part helped me understand how matching 3D points can be used to find the rotation and translation between camera views. RANSAC was useful because some of the image matches can be incorrect, so the transformation should be based on the matches that agree with each other.

I also learned how surface normals can be estimated from depth by fitting a plane to nearby 3D points. The normal map shows the direction of the surfaces using RGB colors.

Overall, this assignment helped me connect image processing, feature matching, camera geometry, point clouds, and 3D surface analysis in one project.
