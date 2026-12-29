import numpy as np, sys
sys.path.insert(0, '/home/claude/rig')
from pose import *; import anim
m = np.load('/home/claude/rigdata/mesh.npz'); P = m['P'].astype(np.float64); w = np.load('/home/claude/rigdata/weights.npz'); J, Wt = w['joints'], w['weights']
sel = np.arange(0, len(P), 15)
for c, (dur, fn) in anim.CLIPS.items():
    mn = 9; nan = False
    for f in range(int(round(dur * 30)) + 1):
        r, tr = fn(f / 30); Q = skin(P[sel], J[sel], Wt[sel], skin_matrices(fk(r, (0, 0, 0), tr))); nan |= bool(np.isnan(Q).any()); mn = min(mn, Q[:, 1].min())
    print(f'{c:9s} lowest vertex over all frames: {mn*1000:7.1f} mm   nan={nan}')
