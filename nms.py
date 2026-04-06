import numpy as np

def non_max_suppression(mag, qdir):
    H, W = mag.shape
    out = np.zeros_like(mag)
    for i in range(1, H-1):
        for j in range(1, W-1):
            d = qdir[i,j]
            val = mag[i,j]
            if d == 0:
                neigh1, neigh2 = mag[i, j-1], mag[i, j+1]
            elif d == 1:
                neigh1, neigh2 = mag[i-1, j+1], mag[i+1, j-1]
            elif d == 2:
                neigh1, neigh2 = mag[i-1, j], mag[i+1, j]
            else: # d==3
                neigh1, neigh2 = mag[i-1, j-1], mag[i+1, j+1]
            if val >= neigh1 and val >= neigh2:
                out[i,j] = val
            else:
                out[i,j] = 0.0
    return out
