[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/6WQDm5h7)

Canny Edge Detector (Assignment 2)
Author: Ashna Masood
Roll No: BSCS23058
Course: Computer Vision
Assignment: #2

#ABOUT
This project implements the Canny Edge Detector from scratch in Python using only basic operations (convolution, gradient computation, non-maximum suppression, and hysteresis).
Each step of the pipeline is explicitly coded and intermediate results are saved for verification and learning purposes.

#HOW TO RUN
python main.py --input_folder input_images --output_folder output_images --input_ext png --output_ext png --sigma 1.0 --T 0.3 --Th 100 --Tl 50
for jpg
python main.py --input_folder input_images --output_folder output_images --input_ext jpg --output_ext jpg --sigma 1.0 --T 0.3 --Th 100 --Tl 50


--output_folder → path to save processed results

--input_ext → input file extension (default: png)

--output_ext → output file extension (default: png)

--sigma → Gaussian sigma (default: 1.0)

--T → cut-off for filter size (default: 0.3)

--Th → high threshold for hysteresis (default: 100)

--Tl → low threshold for hysteresis (default: 50)


#OUTPUT STAGES

For each input image, the following intermediate and final outputs are generated:

fx and fy – Partial derivatives in x and y directions.
→ Shows how the image intensity changes along each axis.

magnitude – Gradient magnitude image.
→ Highlights areas of rapid intensity change (potential edges).
→ Normalized to [0,255] for visualization.

quantized – Gradient directions quantized into 4 bins:

0° → 0 (black)

45° → 85 (dark gray)

90° → 170 (light gray)

135° → 255 (white)
→ Helps visualize edge orientations.

nms – Non-Maximum Suppression result.
→ Thins edges by keeping only local maxima along gradient directions.

final – Final edge map after Hysteresis Thresholding.
→ Weak edges are connected to strong edges, producing clean edge outlines.
