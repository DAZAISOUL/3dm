import numpy as np, json
B = json.load(open('/home/claude/rigdata/skeleton.json')); names = [b['name'] for b in B]; idx = {n: i for i, n in enumerate(names)}
par = np.array([idx[b['parent']] if b['parent'] else -1 for b in B]); head = np.array([b['head'] for b in B], np.float64)
loc = head - np.where(par[:, None] >= 0, head[np.maximum(par, 0)], 0)      # rest local translation
def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])
def qaxis(axis, deg):
    a = np.array(axis, float); a /= np.linalg.norm(a); h = np.radians(deg) / 2
    return np.concatenate([[np.cos(h)], a * np.sin(h)])
def qmat(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def fk(rots, root_t=(0, 0, 0), tr=None):
    """rots: {bone: quaternion(w,x,y,z) local}. Returns world 4x4 per bone."""
    Wm = np.zeros((len(B), 4, 4))
    for i in range(len(B)):
        M = np.eye(4); M[:3, 3] = loc[i]; q = rots.get(names[i])
        if q is not None: M[:3, :3] = qmat(q)
        if i == idx['Root']: M[:3, 3] += root_t
        if tr and names[i] in tr: M[:3, 3] += tr[names[i]]
        Wm[i] = M if par[i] < 0 else Wm[par[i]] @ M
    return Wm
def skin_matrices(Wm):
    S = Wm.copy()
    for i in range(len(B)): S[i][:3, 3] = Wm[i][:3, 3] - Wm[i][:3, :3] @ head[i]     # W * T(-head)
    return S
def skin(P, J, Wt, S):
    out = np.zeros_like(P, np.float64)
    for k in range(4):
        M = S[J[:, k]]; out += Wt[:, k:k+1] * (np.einsum('nij,nj->ni', M[:, :3, :3], P) + M[:, :3, 3])
    return out
