import numpy as np, sys
sys.path.insert(0, '/home/claude/rig')
from rend import *
m = np.load('/home/claude/rigdata/mesh.npz'); P, UV = m['P'], m['UV']
tex = load_tex('/home/claude/rigdata/img1.png')
C = vertex_colors(UV, tex); np.save('/home/claude/rigdata/vcol.npy', C)
f = C.astype(np.float32) / 255; mx = f.max(1); mn = f.min(1); sat = (mx - mn) / np.maximum(mx, 1e-4)
skin = (mx > 0.62) & (sat < 0.38) & (f[:,0] >= f[:,1]) & (f[:,1] >= f[:,2] - 0.02)
dark = mx < 0.30
cls = np.zeros(len(P), np.uint8)    # 0 other(cloth etc) 1 skin 2 dark(hair/black)
cls[skin] = 1; cls[dark] = 2
np.save('/home/claude/rigdata/cls.npy', cls)
pal = np.array([[150,40,90],[240,200,190],[40,40,200]], np.uint8)
imgs = [splat(P, C, v) for v in ('front', 'back', 'side')] + [splat(P, pal[cls], 'front')]
Image.fromarray(np.concatenate(imgs, 1)).save('/home/claude/rigdata/look1.png')
for lo in np.arange(0, 1.6, 0.1):
    s = (P[:,1] >= lo) & (P[:,1] < lo + 0.1)
    print('y %.1f  skin %.2f dark %.2f other %.2f' % (lo, (cls[s]==1).mean(), (cls[s]==2).mean(), (cls[s]==0).mean()))
