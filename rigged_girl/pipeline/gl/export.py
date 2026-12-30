# Static mesh + per-frame bone matrices for the WebGL (real rasteriser) preview.
import sys; sys.path.insert(0, '/home/claude/rig'); sys.path.insert(0, '/home/claude/rig/gl')
import numpy as np, os
import jobs as J3, phys
from pose import *
D = '/home/claude/rig/gl/data'; os.makedirs(D, exist_ok=True)
m = np.load('/home/claude/rigdata/mesh.npz'); P = m['P'].astype('<f4'); N = m['N'].astype('<f4'); UV = m['UV'].astype('<f4'); I = m['I'].astype('<u4')
w = np.load('/home/claude/rigdata/weights.npz'); J = w['joints'].astype('<u2'); W = w['weights'].astype('<f4')
nv = len(P); print(nv, 'verts', len(I) // 3, 'tris', 'UV', UV.shape)
static = np.concatenate([P, N, UV], 1).astype('<f4'); static.tofile(D + '/vtx.bin'); np.concatenate([J.astype('<f4'), W], 1).astype('<f4').tofile(D + '/skin.bin'); I.tofile(D + '/idx.bin')
import shutil; shutil.copy('/home/claude/rigdata/img1.png', D + '/tex.png')
NB = len(names); frames = []; meta = []
for k, clip, t, yaw, label in J3.jobs:
    r, tr = phys.at(clip, t); S = skin_matrices(fk(r, (0, 0, 0), tr)); frames.append(S.transpose(0, 2, 1).reshape(-1).astype('<f4')); meta.append(dict(yaw=float(yaw), label=label))
np.concatenate(frames).tofile(D + '/bones.bin')
import json; json.dump(dict(nv=nv, ni=len(I), nb=NB, nf=len(frames), frames=meta), open(D + '/meta.json', 'w'))
print(NB, 'bones', len(frames), 'frames')
