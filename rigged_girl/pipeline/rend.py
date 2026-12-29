import numpy as np
from PIL import Image
def splat(P, C, view='front', W=560, H=900, ymin=None, ymax=None, pad=0.04, size=2, x0=None, span=None):
    """Point-splat z-buffer render. view front=look along -z from +z (x right), back, side (z to the right)."""
    if view == 'front':   u, d, sgn = P[:,0], P[:,2], 1
    elif view == 'back':  u, d, sgn = -P[:,0], -P[:,2], 1
    elif view == 'side':  u, d, sgn = P[:,2], -P[:,0], 1
    else: raise ValueError
    y = P[:,1]
    ymin = y.min() - pad if ymin is None else ymin; ymax = y.max() + pad if ymax is None else ymax
    sc = (H - 1) / (ymax - ymin); cu = (u.mean() if x0 is None else x0)
    px = ((u - cu) * sc + W / 2).astype(int); py = ((ymax - y) * sc).astype(int)
    order = np.argsort(d)            # far first, near last (near overwrites)
    img = np.full((H, W, 3), 28, np.uint8)
    for dx in range(size):
        for dy in range(size):
            qx, qy = px[order] + dx, py[order] + dy
            ok = (qx >= 0) & (qx < W) & (qy >= 0) & (qy < H)
            img[qy[ok], qx[ok]] = C[order][ok]
    return img
def load_tex(path):
    return np.asarray(Image.open(path).convert('RGB'))
def vertex_colors(UV, tex):
    h, w = tex.shape[:2]
    u = np.clip((UV[:,0] % 1) * (w - 1), 0, w - 1).astype(int); v = np.clip((UV[:,1] % 1) * (h - 1), 0, h - 1).astype(int)
    return tex[v, u]
