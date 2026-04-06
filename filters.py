import math
import numpy as np
#step 1
def calculate_filter_size(sigma, T):
    if not (0 < T < 1):
        raise ValueError("T must be in (0,1)")
    sHalf = int(round(math.sqrt(-math.log(T) * 2.0 * sigma * sigma)))
    N = 2 * sHalf + 1
    return N   # odd size

def calculate_gradient(filter_size, sigma, scale_to_int=255.0):
    sHalf = (filter_size - 1) // 2
    xs = np.arange(-sHalf, sHalf+1, dtype=np.float64)
    ys = np.arange(-sHalf, sHalf+1, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    denom = 2.0 * sigma * sigma
    G = np.exp(-(X*X + Y*Y) / denom)
    Gx = (-X / (sigma**2)) * G
    Gy = (-Y / (sigma**2)) * G
    Gx_i = np.round(Gx * scale_to_int).astype(np.int32)
    Gy_i = np.round(Gy * scale_to_int).astype(np.int32)
    return Gx_i, Gy_i, float(scale_to_int)