# Skin weights: envelope distance (distance / bone radius) with softmax falloff, region rules, Laplacian smoothing, top-4.
import numpy as np, json, time
from scipy.sparse import coo_matrix, diags
t0 = time.time()
m = np.load('/home/claude/rigdata/mesh.npz'); P = m['P'].astype(np.float32); I = m['I'].reshape(-1, 3).astype(np.int64)
cls = np.load('/home/claude/rigdata/cls.npy')
B = json.load(open('/home/claude/rigdata/skeleton.json')); names = [b['name'] for b in B]; nb = len(B)
H = np.array([b['head'] for b in B], np.float32); T = np.array([b['tail'] for b in B], np.float32); R = np.array([b['r'] for b in B], np.float32)
# unique positions (UV/normal seams share a position and must share weights)
q = np.round(P * 1e5).astype(np.int64); _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
U = P[first]; ucls = cls[first]; n = len(U); print('unique', n)
idx = {nm: i for i, nm in enumerate(names)}
is_hair = np.array([nm.startswith('hair_') for nm in names]); is_fing = np.array([('Hand' in nm and nm not in ('LeftHand', 'RightHand')) for nm in names])
D = np.zeros((n, nb), np.float32)
Dv = (T - H); L2 = np.maximum((Dv ** 2).sum(1), 1e-9)
for a in range(0, n, 60000):
    p = U[a:a+60000, None, :] - H[None]; s = np.clip((p * Dv[None]).sum(2) / L2[None], 0, 1)
    D[a:a+60000] = np.linalg.norm(p - s[..., None] * Dv[None], axis=2) / R[None]
D[:, idx['Root']] = 1e3
y = U[:, 1]
# pelvis must not claim the thighs: penalise Hips below the hip joint line
D[:, idx['Hips']] += np.clip((0.84 - y) / 0.10, 0, None)
upper = y > 1.27
# head-area rules: skin may not use hair chains; hair-class vertices compete with Head/Neck/chains only
D[np.ix_(upper & (ucls == 1), np.where(is_hair)[0])] += 50
# hair chains only matter near the head
D[np.ix_(~upper, np.where(is_hair)[0])] += 50
K = 10.0
dm = D.min(1, keepdims=True); W = np.exp(-K * (D - dm)); W[D - dm > 0.8] = 0
W /= W.sum(1, keepdims=True)
# face features (eyes, brows, lashes) sit closer to the head axis than the bangs shell: they follow the Head only
rad = np.hypot(U[:, 0], U[:, 2] - 0.02); face = upper & (ucls == 2) & (rad < 0.14) & (U[:, 2] > 0.0) & (y < 1.52)
Hd0 = np.zeros_like(W); Hd0[:, idx['Head']] = 1; W[face] = Hd0[face]
# scalp stays rigid: above y=1.50 hair-class vertices follow the Head bone only
hair_v = upper & (ucls == 2); t = np.clip((y - 1.44) / 0.06, 0, 1) * hair_v
Hd = np.zeros_like(W); Hd[:, idx['Head']] = 1
W = W * (1 - t[:, None]) + Hd * t[:, None]
# Laplacian smoothing over the welded mesh
Tn = inv[I]; e = np.concatenate([Tn[:, [0, 1]], Tn[:, [1, 2]], Tn[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]])
A = coo_matrix((np.ones(len(e), np.float32), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr(); A.data[:] = 1
Ah = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
keep_rigid = t > 0.99
for it in range(6):
    W2 = 0.5 * W + 0.5 * (Ah @ W); W2[keep_rigid] = W[keep_rigid]; W = W2.astype(np.float32)
# top 4
top = np.argsort(-W, 1)[:, :4]; tw = np.take_along_axis(W, top, 1); tw /= np.maximum(tw.sum(1, keepdims=True), 1e-9)
np.savez('/home/claude/rigdata/weights.npz', joints=top.astype(np.uint8)[inv], weights=tw.astype(np.float32)[inv])
print('done %.0fs' % (time.time() - t0))
# report dominant bone counts
dom = top[:, 0]; cnt = np.bincount(dom, minlength=nb)
print({names[i]: int(c) for i, c in enumerate(cnt) if c > 3000})
