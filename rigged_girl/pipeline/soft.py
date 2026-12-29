# Append soft-tissue bones (bust, glutes, upper thighs) to the skeleton and blend them into the base skin weights.
# Bones are translation-driven: phys.py bakes a spring offset into their local translation each frame.
import numpy as np, json
B = [b for b in json.load(open('/home/claude/rigdata/skeleton_base.json'))]
w = np.load('/home/claude/rigdata/weights_base.npz'); J, Wt = w['joints'].astype(np.int64), w['weights'].astype(np.float32)
m = np.load('/home/claude/rigdata/mesh.npz'); P = m['P'].astype(np.float32)
SOFT = {  # name: (parent, centre xyz (left side +x), sigma, front/back gate)
    'bust':  ('Spine2', (0.085, 1.15, 0.12), 0.10, ('z>', 0.03)),
    'glute': ('Hips',   (0.100, 0.82, -0.08), 0.11, ('z<', 0.02)),
    'thigh': ('{S}UpLeg', (0.130, 0.68, 0.0), 0.11, None)}
nb0 = len(B); new = []; slots = []
for key, (par, c, sg, gate) in SOFT.items():
    for S, sx in (('Left', 1), ('Right', -1)):
        nm = f'soft_{key}_{S[0]}'; cc = np.array([c[0] * sx, c[1], c[2]])
        B.append(dict(name=nm, parent=par.format(S=S), head=[float(x) for x in cc], tail=[float(cc[0]), float(cc[1]), float(cc[2] + 0.03)], r=0.05))
        d2 = ((P - cc) ** 2).sum(1); g = np.exp(-d2 / sg ** 2).astype(np.float32)
        if gate: g *= (P[:, 2] > gate[1]) if gate[0] == 'z>' else (P[:, 2] < gate[1])
        g *= (P[:, 0] * sx > 0.01)        # never cross the midline
        # do not let soft bones grab hands/arms
        slots.append((len(B) - 1, g))
J5 = [J]; W5 = [Wt]
for bi, g in slots:
    Wt = Wt * (1 - g[:, None]); J = np.concatenate([J, np.full((len(J), 1), bi)], 1); Wt = np.concatenate([Wt, g[:, None]], 1)
    o = np.argsort(-Wt, 1)[:, :4]; J = np.take_along_axis(J, o, 1); Wt = np.take_along_axis(Wt, o, 1); Wt /= np.maximum(Wt.sum(1, keepdims=True), 1e-9)
np.savez('/home/claude/rigdata/weights.npz', joints=J.astype(np.uint8), weights=Wt.astype(np.float32))
json.dump(B, open('/home/claude/rigdata/skeleton.json', 'w'), indent=1)
for bi, g in slots: print(B[bi]['name'], 'verts with weight>0.5:', int((g > 0.5).sum()), ' >0.05:', int((g > 0.05).sum()))
print(len(B), 'bones')
