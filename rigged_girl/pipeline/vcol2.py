# vertex colours for the preview without the dark seam dots: replace isolated dark outliers by the median of the 6 nearest neighbours
import numpy as np
from scipy.spatial import cKDTree
m = np.load('/home/claude/rigdata/mesh.npz'); P = m['P'].astype(np.float32); C = np.load('/home/claude/rigdata/vcol.npy').astype(np.float32)
_, nn = cKDTree(P).query(P, k=7, workers=2)
for it in range(2):
    med = np.median(C[nn], axis=1); lum = lambda c: c @ np.array([.3, .59, .11], np.float32)
    bad = lum(C) < 0.62 * lum(med)
    print('pass', it, 'replaced', int(bad.sum()), 'of', len(P)); C[bad] = med[bad]
np.save('/home/claude/rigdata/vcol2.npy', C.astype(np.uint8))
