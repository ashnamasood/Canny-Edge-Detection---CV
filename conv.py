# conv.py
import numpy as np

def convolve2d(image, kernel, pad_mode='reflect'):
    H, W = image.shape
    kH, kW = kernel.shape
    ph, pw = kH // 2, kW // 2
    padded = np.pad(image, ((ph,ph),(pw,pw)), mode=pad_mode)
    out = np.zeros_like(image, dtype=np.float64)
    for r in range(H):
        for c in range(W):
            region = padded[r:r+kH, c:c+kW]
            out[r,c] = np.sum(region * kernel)
    return out
