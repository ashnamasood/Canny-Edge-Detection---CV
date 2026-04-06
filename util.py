from PIL import Image
import numpy as np, os

def read_gray(path):
    return np.array(Image.open(path).convert('L'), dtype=np.float32)

def save_gray_scaled(a, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    amin, amax = float(a.min()), float(a.max())
    if amax > amin:
        out = ((a - amin) / (amax - amin) * 255.0).round().astype('uint8')
    else:
        out = np.clip(a, 0, 255).astype('uint8')
    Image.fromarray(out).save(path)
