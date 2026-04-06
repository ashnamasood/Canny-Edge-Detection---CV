#ashna masood
#bscs23058
#asm 2
import os
import argparse
import cv2
import numpy as np
from filters import calculate_filter_size, calculate_gradient
from conv import convolve2d
from grads import compute_mag_dir, quantize_angles
from nms import non_max_suppression
from hysteresis import hysteresis

def parse_args():
    parser = argparse.ArgumentParser(description="Canny Edge Detector Implementation")
    parser.add_argument("--input_folder", type=str, required=True)
    parser.add_argument("--output_folder", type=str, required=True)
    parser.add_argument("--input_ext", type=str, default="png")
    parser.add_argument("--output_ext", type=str, default="png")
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--T", type=float, default=0.3)
    parser.add_argument("--Th", type=float, default=100)  # high threshold
    parser.add_argument("--Tl", type=float, default=50)   # low threshold
    return parser.parse_args()


def process_image(image_path, output_folder, args):
    name = os.path.splitext(os.path.basename(image_path))[0]
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Step 1: Generate masks
    N = calculate_filter_size(args.sigma, args.T)
    Gx, Gy, scale = calculate_gradient(N, args.sigma)

    # Step 2: Convolve with image
    fx = convolve2d(img, Gx)
    fy = convolve2d(img, Gy)
    cv2.imwrite(os.path.join(output_folder, f"{name}_fx_{args.sigma}.{args.output_ext}"), fx)
    cv2.imwrite(os.path.join(output_folder, f"{name}_fy_{args.sigma}.{args.output_ext}"), fy)

    # Step 3: Gradient magnitude
    mag, ang, fx_scaled, fy_scaled = compute_mag_dir(fx, fy, scale)
    mag_norm = ((mag - mag.min()) / (mag.max() - mag.min()) * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_folder, f"{name}_magnitude_{args.sigma}.{args.output_ext}"), mag_norm)

    # Step 4: Gradient direction (quantization)
    qdir = quantize_angles(ang)
    qdir_vis = (qdir * 85).astype(np.uint8)   # 0→0, 1→85, 2→170, 3→255
    cv2.imwrite(os.path.join(output_folder, f"{name}_quantized_{args.sigma}.{args.output_ext}"), qdir_vis)

    # Step 5: Non-maxima suppression
    nms = non_max_suppression(mag, qdir)
    cv2.imwrite(os.path.join(output_folder, f"{name}_nms_{args.sigma}.{args.output_ext}"), nms.astype(np.uint8))


    # Step 6: Hysteresis thresholding
    edges = hysteresis(nms, args.Tl, args.Th)   # careful with order of Tl, Th
    edges_vis = (edges * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_folder, f"{name}_final_{args.sigma}.{args.output_ext}"), edges_vis)

def main():
    args = parse_args()
    os.makedirs(args.output_folder, exist_ok=True)

    for file in os.listdir(args.input_folder):
        if file.endswith(args.input_ext):
            image_path = os.path.join(args.input_folder, file)
            process_image(image_path, args.output_folder, args)

if __name__ == "__main__":
    main()
