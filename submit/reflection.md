# Homework 4 Reflection

For this homework I made a program that takes the three RGB-D images and combines them into one 3D point cloud. I loaded the RGB images and depth maps first and used the camera matrix and depth scale to convert the pixels into 3D points.

For the first part, I found Harris corners in each image. I changed the images to grayscale, calculated the x and y derivatives, smoothed the values, and calculated the Harris response. After non-maximum suppression, I kept the 100 strongest corners from each image. I used `k = 0.04` and the 5x5 Gaussian filter from the assignment.

I then checked the depth at each corner. Corners with a depth of zero were removed, and the other corners were converted to 3D points. To match the images, I used a 5x5 rank transform and compared the corners using SAD over 11x11 windows. I kept the 10 best matches between image 2 and image 1, and between image 2 and image 3.

For the pose estimation, I used SVD and RANSAC. RANSAC used three non-collinear points, 2,000 iterations, and a 0.05 meter inlier threshold. The image 2 to image 1 pose had 9 out of 10 inliers with a mean error of 0.011321 m. The image 2 to image 3 pose also had 9 out of 10 inliers with a mean error of 0.010468 m.

After getting the poses, I converted every valid depth pixel into a colored 3D point. I transformed the points from images 1 and 3 into the coordinate system of image 2 and left image 2 where it was. The final point cloud had 667,161 colored points and was saved as `pointcloud.ply`.

For Problem 2, I used the depth image to create 3D points and fit a plane to the valid points in each 7x7 neighborhood. The normal of the plane was converted into an RGB value to create `normalmap.png`. Pixels with zero depth were set to black. I also used the sign correction from the assignment because a plane normal can point in either direction.

The other output files include the Harris corner images, the match visualizations, the 3D corner files, and the pose files. Everything is in the `submit` folder. I ran the program with:

```bash
python3.15 submit/hw4.py
```

The main thing I learned was how RGB-D images can be used to reconstruct a 3D scene. The RGB images give the colors and features, and the depth images give the distance needed for the 3D points. I also learned how Harris corners and rank transforms help with matching, and how RANSAC helps remove bad matches when estimating the camera poses.

I learned that surface normals can be estimated from depth by fitting a plane to nearby 3D points. Overall, this homework helped me connect image processing, feature matching, camera geometry, point clouds, and surface normals together in one project.
