# Jelly layer: ~160 translation-driven soft bones sampled over torso, hips, thighs, calves-above-boot and upper arms.
import numpy as np, json
from scipy.spatial import cKDTree
rng = np.random.default_rng(7)
B = json.load(open('/home/claude/rigdata/skeleton_base.json')); names = [b['name'] for b in B]; nb0 = len(B); idx = {n: i for i, n in enumerate(names)}
w = np.load('/home/claude/rigdata/weights_base.npz'); J, Wt = w['joints'].astype(np.int64), w['weights'].astype(np.float32)
m = np.load('/home/claude/rigdata/mesh.npz'); P = m['P'].astype(np.float32); cls = np.load('/home/claude/rigdata/cls.npy')
ELIG = {'Hips', 'Spine', 'Spine1', 'Spine2', 'LeftArm', 'RightArm', 'LeftUpLeg', 'RightUpLeg', 'LeftLeg', 'RightLeg', 'LeftShoulder', 'RightShoulder'}
eb = np.array([n in ELIG for n in names]); dom = J[:, 0]
# eligibility must depend on POSITION only (not on a vertex's own class/weights), otherwise stacked layers (skin / cloth / speckle shells) get different
# jelly amounts at the same spot and peel apart. So: share of rigid weight on torso/leg/upper-arm bones, averaged over the 16 nearest vertices, times a height ramp.
ew = (Wt * eb[J]).sum(1).astype(np.float32); _, nn16 = cKDTree(P).query(P, k=16, workers=2); ews = ew[nn16].mean(1)
ss = lambda a, b, x: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
yr = (ss(0.40, 0.52, P[:, 1]) * (1 - ss(1.32, 1.42, P[:, 1]))).astype(np.float32); esoft = (ss(0.35, 0.75, ews) * yr).astype(np.float32)
elig = esoft > 0.7
# joint mask: soft motion fades out near joints so bending stays clean
JNT = [('LeftLeg', .08), ('RightLeg', .08), ('LeftForeArm', .07), ('RightForeArm', .07), ('LeftArm', .06), ('RightArm', .06), ('LeftUpLeg', .05), ('RightUpLeg', .05), ('LeftFoot', .09), ('RightFoot', .09), ('Neck', .09)]
mask = np.ones(len(P), np.float32)
for nm, r in JNT:
    d = np.linalg.norm(P - np.array(B[idx[nm]]['head'], np.float32), axis=1); mask *= (1 - np.exp(-(d / r) ** 2)).astype(np.float32)
pool = np.where(elig)[0]; pool = pool[rng.permutation(len(pool))[:80000]]; Q = P[pool]
# farthest point sampling
NS = 160; sel = [0]; dmin = np.linalg.norm(Q - Q[0], axis=1)
for _ in range(NS - 1):
    i = int(np.argmax(dmin)); sel.append(i); dmin = np.minimum(dmin, np.linalg.norm(Q - Q[i], axis=1))
C = Q[sel].copy()                                   # centres on the surface
nbr_d, nbr = cKDTree(C).query(C, k=6); sig = (nbr_d[:, 1:4].mean(1) * 1.3).astype(np.float32)
nbr = nbr[:, 1:]                                    # 5 neighbours
tree = cKDTree(P[elig]); ev = np.where(elig)[0]
parent = np.array([names[dom[ev[tree.query(c)[1]]]] if eb[dom[ev[tree.query(c)[1]]]] else 'Spine2' for c in C])
side = np.where(C[:, 0] > 0, 'L', 'R')
def region(c, par):
    if 1.0 < c[1] < 1.32 and c[2] > 0.04: return 'bust'
    if c[2] < -0.03 and 0.68 < c[1] < 0.98: return 'glute'
    if 'Leg' in par: return 'leg'
    if 'Arm' in par or 'Shoulder' in par: return 'arm'
    return 'torso'
PAR = {'bust': (2.0, 0.07, 0.060), 'glute': (1.9, 0.07, 0.048), 'leg': (2.3, 0.09, 0.038), 'arm': (2.7, 0.10, 0.030), 'torso': (2.4, 0.09, 0.035)}
reg = [region(c, p) for c, p in zip(C, parent)]
for k in range(NS):
    B.append(dict(name=f'soft_{k:03d}_{reg[k]}_{side[k]}', parent=str(parent[k]), head=[float(x) for x in C[k]], tail=[float(C[k][0]), float(C[k][1]), float(C[k][2] + 0.03)], r=0.04))
# vertex weights
d, ii = cKDTree(C).query(P, k=8, workers=2); wv = np.exp(-(d / sig[ii]) ** 2).astype(np.float32)
g = np.clip(wv.sum(1), 0, 1) * mask * esoft; g[g < 0.02] = 0
o = np.argsort(-wv, 1); wv = np.take_along_axis(wv, o, 1); ii = np.take_along_axis(ii, o, 1)
act = g > 0.02; newJ = J.copy(); newW = Wt.copy()
parid = np.array([names.index(p) for p in parent])
# jelly vertices: 2 soft bones + their 2 rigid parents, same weights for every layer at the same spot (skin, cloth) so layers cannot shear apart
sw = wv[act][:, :2]; sw = sw / np.maximum(sw.sum(1, keepdims=True), 1e-9); gg = g[act][:, None]; s1 = ii[act][:, 0]; s2 = ii[act][:, 1]
p1 = parid[s1]; p2 = parid[s2]; same = p1 == p2
wj = np.stack([gg[:, 0] * sw[:, 0], gg[:, 0] * sw[:, 1], (1 - gg[:, 0]) * sw[:, 0], (1 - gg[:, 0]) * sw[:, 1]], 1)
jj = np.stack([nb0 + s1, nb0 + s2, p1, p2], 1)
wj[same, 2] += wj[same, 3]; wj[same, 3] = 0
newJ[act] = jj; newW[act] = wj
newW /= np.maximum(newW.sum(1, keepdims=True), 1e-9)
assert len(B) <= 255
np.savez('/home/claude/rigdata/weights.npz', joints=newJ.astype(np.uint8), weights=newW.astype(np.float32))
json.dump(B, open('/home/claude/rigdata/skeleton.json', 'w'), indent=1)
np.savez('/home/claude/rigdata/soft_meta.npz', par=np.array([names.index(p) for p in parent]), nbr=nbr, freq=np.array([PAR[r][0] for r in reg]), zeta=np.array([PAR[r][1] for r in reg]), lim=np.array([PAR[r][2] for r in reg]))
print(len(B), 'bones;', int(act.sum()), 'jelly vertices;', {r: reg.count(r) for r in PAR}, 'sigma mean %.3f' % sig.mean())
