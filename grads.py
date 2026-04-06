import numpy as np

def compute_mag_dir(fx_raw, fy_raw, scale=1.0):
    fx = fx_raw / scale
    fy = fy_raw / scale
    mag = np.hypot(fx, fy)   
    ang = np.degrees(np.arctan2(fy, fx))   
    ang = (ang + 360.0) % 360.0            
    return mag, ang, fx, fy

def quantize_angles(ang):
    
    a = (ang + 180.0) % 180.0   # map to [0,180)
    q = np.zeros_like(a, dtype=np.uint8)
    # mapping to 0: 0° (horizontal), 1: 45°, 2: 90°, 3: 135°
    q[(0 <= a) & (a < 22.5)] = 0
    q[(a >= 157.5) & (a < 180)] = 0
    q[(a >= 22.5) & (a < 67.5)] = 1
    q[(a >= 67.5) & (a < 112.5)] = 2
    q[(a >= 112.5) & (a < 157.5)] = 3
    return q

