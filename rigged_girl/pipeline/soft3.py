# Whole-body jelly: ~520 translation-driven soft bones sampled over the entire body below the neck (torso, bust, hips, thighs, calves, upper arms, forearms).
# Each bone is a damped spring in the anchor frame, driven by the DELAYED acceleration of its anchor (delay grows with distance from the pelvis, so a kick travels
# through the body as a wave) and coupled to its 5 neighbours (waves spread and decay). Baked into the clips by phys.py.
import numpy as np, json
from scipy.spatial import cKDTree
rng = np.random.default_rng(7)
NS = 520; C_WAVE = 1.8          # bones, wave speed m/s
B = json.load(open('/home/claude/rigdata/skeleton_base.json')); names = [b['name'] for b in B]; nb0 = len(B); idx = {n: i for i, n in enumerate(names)}
w = np.load('/home/claude/rigdata/weights_base.npz'); J, Wt = w['joints'].astype(np.int64), w['weights'].astype(np.float32)
m = np.load('/home/claude/rigdata/mesh.npz'); P = m['P'].astype(np.float32)
ELIG = {'Hips', 'Spine', 'Spine1', 'Spine2', 'LeftArm', 'RightArm', 'LeftForeArm', 'RightForeArm', 'LeftUpLeg', 'RightUpLeg', 'LeftLeg', 'RightLeg', 'LeftShoulder', 'RightShoulder'}
eb = np.array([n in ELIG for n in names]); dom = J[:, 0]
# eligibility depends on POSITION only (neighbour-averaged), so stacked layers (skin / cloth) always get the same jelly and cannot peel apart
ew = (Wt * eb[J]).sum(1).astype(np.float32); _, nn16 = cKDTree(P).query(P, k=16, workers=2); ews = ew[nn16].mean(1)
ss = lambda a, b, x: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
yr = (ss(0.40, 0.52, P[:, 1]) * (1 - ss(1.32, 1.42, P[:, 1]))).astype(np.float32); esoft = (ss(0.35, 0.75, ews) * yr).astype(np.float32)
elig = esoft > 0.7
JNT = [('LeftLeg', .07), ('RightLeg', .07), ('LeftForeArm', .06), ('RightForeArm', .06), ('LeftArm', .05), ('RightArm', .05), ('LeftUpLeg', .045), ('RightUpLeg', .045), ('LeftFoot', .07), ('RightFoot', .07), ('LeftHand', .05), ('RightHand', .05), ('Neck', .08)]
mask = np.ones(len(P), np.float32)
for nm, r in JNT:
    d = np.linalg.norm(P - np.array(B[idx[nm]]['head'], np.float32), axis=1); mask *= (1 - np.exp(-(d / r) ** 2)).astype(np.float32)
pool = np.where(elig)[0]; pool = pool[rng.permutation(len(pool))[:150000]]; Q = P[pool]
sel = [0]; dmin = np.linalg.norm(Q - Q[0], axis=1)
for _ in range(NS - 1):
    i = int(np.argmax(dmin)); sel.append(i); dmin = np.minimum(dmin, np.linalg.norm(Q - Q[i], axis=1))
C = Q[sel].copy()
nbr_d, nbr = cKDTree(C).query(C, k=6); sig = (nbr_d[:, 1:4].mean(1) * 1.3).astype(np.float32); nbr = nbr[:, 1:]
tree = cKDTree(P[elig]); ev = np.where(elig)[0]; near = ev[tree.query(C)[1]]
parent = np.array([names[dom[v]] if eb[dom[v]] else 'Spine2' for v in near]); side = np.where(C[:, 0] > 0, 'L', 'R')
def region(c, p):
    if 1.0 < c[1] < 1.32 and c[2] > 0.04: return 'bust'
    if c[2] < -0.03 and 0.68 < c[1] < 0.98 and 'Leg' in p: return 'glute'
    if p.endswith('UpLeg'): return 'leg'
    if p.endswith('Leg'): return 'calf'
    if 'ForeArm' in p: return 'forearm'
    if 'Arm' in p or 'Shoulder' in p: return 'arm'
    return 'torso'
PAR = {'bust': (2.7, 0.07, 0.070), 'glute': (2.6, 0.07, 0.060), 'leg': (3.0, 0.09, 0.045), 'calf': (3.4, 0.11, 0.030), 'arm': (3.3, 0.10, 0.035), 'forearm': (3.8, 0.12, 0.022), 'torso': (3.1, 0.09, 0.045)}
reg = [region(c, p) for c, p in zip(C, parent)]
for k in range(NS):
    B.append(dict(name=f'soft_{k:03d}_{reg[k]}_{side[k]}', parent=str(parent[k]), head=[float(x) for x in C[k]], tail=[float(C[k][0]), float(C[k][1]), float(C[k][2] + 0.03)], r=0.03))
d, ii = cKDTree(C).query(P, k=8, workers=2); wv = np.exp(-(d / sig[ii]) ** 2).astype(np.float32)
g = np.clip(wv.sum(1), 0, 1) * mask * esoft; g[g < 0.02] = 0
o = np.argsort(-wv, 1); wv = np.take_along_axis(wv, o, 1); ii = np.take_along_axis(ii, o, 1)
act = g > 0.02; newJ = J.copy().astype(np.int64); newW = Wt.copy(); parid = np.array([names.index(p) for p in parent])
i3 = ii[act][:, :3]; w3 = wv[act][:, :3]; gg = g[act][:, None]; p3 = parid[i3]; same3 = (p3[:, 0] == p3[:, 1]) & (p3[:, 0] == p3[:, 2])
# case A: the 3 nearest bones share one parent -> 3 soft bones + that parent.  case B: otherwise 2 soft bones + their 2 parents (smooth hand-over between rigid parents)
w3n = w3 / np.maximum(w3.sum(1, keepdims=True), 1e-9); w2n = w3[:, :2] / np.maximum(w3[:, :2].sum(1, keepdims=True), 1e-9)
JA = np.stack([nb0 + i3[:, 0], nb0 + i3[:, 1], nb0 + i3[:, 2], p3[:, 0]], 1); WA = np.concatenate([gg * w3n, 1 - gg], 1)
JB = np.stack([nb0 + i3[:, 0], nb0 + i3[:, 1], p3[:, 0], p3[:, 1]], 1); WB = np.stack([gg[:, 0] * w2n[:, 0], gg[:, 0] * w2n[:, 1], (1 - gg[:, 0]) * w2n[:, 0], (1 - gg[:, 0]) * w2n[:, 1]], 1)
sm = p3[:, 0] == p3[:, 1]; WB[sm, 2] += WB[sm, 3]; WB[sm, 3] = 0
newJ[act] = np.where(same3[:, None], JA, JB); newW[act] = np.where(same3[:, None], WA, WB)
newW /= np.maximum(newW.sum(1, keepdims=True), 1e-9)
assert len(B) < 65535
np.savez('/home/claude/rigdata/weights.npz', joints=newJ.astype(np.uint16), weights=newW.astype(np.float32))
json.dump(B, open('/home/claude/rigdata/skeleton.json', 'w'), indent=1)
delay = np.round(np.linalg.norm(C - np.array([0, 0.92, 0.0]), axis=1) / C_WAVE * 30).astype(int)
np.savez('/home/claude/rigdata/soft_meta.npz', par=parid, nbr=nbr, freq=np.array([PAR[r][0] for r in reg]), zeta=np.array([PAR[r][1] for r in reg]), lim=np.array([PAR[r][2] for r in reg]), delay=delay)
print(len(B), 'bones;', int(act.sum()), 'jelly vertices (%.0f%% of mesh); case A %.0f%%' % (100 * act.mean(), 100 * same3.mean()), {r: reg.count(r) for r in PAR}, 'sigma mean %.3f' % sig.mean(), 'delay frames max', delay.max())
