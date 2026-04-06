import numpy as np
from collections import deque

def hysteresis(nms, Tl, Th):
    H, W = nms.shape
    out = np.zeros((H,W), dtype=np.uint8)
    strong = nms >= Th
    weak = (nms >= Tl) & (nms < Th)
    # zero border as requested
    out[0,:] = out[-1,:] = out[:,0] = out[:,-1] = 0
    stack = deque(zip(*np.nonzero(strong)))
    for (i,j) in stack:
        out[i,j] = 1
    while stack:
        i, j = stack.pop()
        for di in (-1,0,1):
            for dj in (-1,0,1):
                ni, nj = i + di, j + dj
                if 0 <= ni < H and 0 <= nj < W:
                    if weak[ni, nj] and out[ni, nj] == 0:
                        out[ni, nj] = 1
                        stack.append((ni, nj))
    return out
