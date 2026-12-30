# Independent glTF reader: structure checks + skinning evaluated with glTF rules, compared with the pipeline's own FK.
import numpy as np, json, struct, sys, io
from PIL import Image
path = sys.argv[1]
d = open(path, 'rb').read(); magic, ver, total = struct.unpack_from('<4sII', d, 0); assert magic == b'glTF' and ver == 2 and total == len(d), 'header'
jl = struct.unpack_from('<I', d, 12)[0]; g = json.loads(d[20:20 + jl]); bo = 20 + jl + 8; bl = struct.unpack_from('<I', d, 20 + jl)[0]
assert bo + bl == len(d)
ok = lambda c, msg: print(('PASS ' if c else 'FAIL ') + msg)
def acc(i):
    a = g['accessors'][i]; v = g['bufferViews'][a['bufferView']]; o = bo + v['byteOffset'] + a.get('byteOffset', 0)
    nc = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}[a['type']]; dt = {5126: '<f4', 5121: 'u1', 5123: '<u2', 5125: '<u4'}[a['componentType']]
    assert v['byteOffset'] % 4 == 0 and o + a['count'] * nc * np.dtype(dt).itemsize <= bo + bl, 'bounds'
    return np.frombuffer(d, dt, a['count'] * nc, o).reshape(a['count'], nc)
pr = g['meshes'][0]['primitives'][0]; A = pr['attributes']
P = acc(A['POSITION']).astype(np.float64); Jn = acc(A['JOINTS_0']).astype(int); Wt = acc(A['JOINTS_0'] and A['WEIGHTS_0']).astype(np.float64); Ix = acc(pr['indices']).ravel()
nj = len(g['skins'][0]['joints'])
ok(Ix.max() < len(P) and len(Ix) % 3 == 0, f'indices valid ({len(Ix)//3} tris, {len(P)} verts)')
ok(Jn.max() < nj and np.allclose(Wt.sum(1), 1, atol=1e-4), f'joint ids < {nj}, weights sum to 1 (max err {abs(Wt.sum(1)-1).max():.2e}), max influences {int((Wt>0).sum(1).max())}')
bb = g['accessors'][A['POSITION']]; ok(np.allclose(P.min(0), bb['min'], atol=1e-5) and np.allclose(P.max(0), bb['max'], atol=1e-5), 'position min/max match')
ok(abs(P[:, 1].max() - P[:, 1].min() - 1.6) < 0.002 and abs(P[:, 1].min()) < 0.002, f'height {P[:,1].max()-P[:,1].min():.4f} m, feet at y={P[:,1].min():.4f}')
for im in g['images']:
    v = g['bufferViews'][im['bufferView']]; img = Image.open(io.BytesIO(d[bo + v['byteOffset']: bo + v['byteOffset'] + v['byteLength']])); ok(img.size == (4096, 4096), f"texture {im['name'][:40]} {img.size}")
nodes = g['nodes']; parent = {c: i for i, n in enumerate(nodes) for c in n.get('children', [])}
sk = g['skins'][0]; IBM = acc(sk['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
def qm(q):
    x, y, z, w = q; return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def slerp(a, b, t):
    dd = a @ b
    if dd < 0: b, dd = -b, -dd
    if dd > 0.9995: r = a + t * (b - a); return r / np.linalg.norm(r)
    th = np.arccos(dd); return (np.sin((1 - t) * th) * a + np.sin(t * th) * b) / np.sin(th)
def sample(anim, t):
    T = {}; R = {}
    for ch in anim['channels']:
        s = anim['samplers'][ch['sampler']]; ti = acc(s['input']).ravel(); out = acc(s['output']); tt = min(max(t, ti[0]), ti[-1])
        k = min(np.searchsorted(ti, tt, side='right') - 1, len(ti) - 2); u = (tt - ti[k]) / (ti[k + 1] - ti[k])
        v = slerp(out[k].astype(float), out[k + 1].astype(float), u) if ch['target']['path'] == 'rotation' else out[k] * (1 - u) + out[k + 1] * u
        (R if ch['target']['path'] == 'rotation' else T)[ch['target']['node']] = v
    return T, R
def world(T, R):
    Wm = {}
    def get(i):
        if i in Wm: return Wm[i]
        n = nodes[i]; M = np.eye(4); M[:3, :3] = qm(R[i] if i in R else n.get('rotation', [0, 0, 0, 1])); M[:3, 3] = T[i] if i in T else n.get('translation', [0, 0, 0])
        Wm[i] = (get(parent[i]) @ M) if i in parent else M; return Wm[i]
    return [get(j) for j in sk['joints']]
def skin_at(anim, t, sel):
    T, R = sample(anim, t); Wj = world(T, R); S = np.array([Wj[i] @ IBM[i] for i in range(nj)]); out = np.zeros((len(sel), 3))
    for k in range(4):
        M = S[Jn[sel, k]]; out += Wt[sel, k:k+1] * (np.einsum('nij,nj->ni', M[:, :3, :3], P[sel]) + M[:, :3, 3])
    return out
# compare with the pipeline's FK for several frames of several clips
sys.path.insert(0, '/home/claude/rig')
import anim as AN; from pose import *
sel = np.arange(0, len(P), 40); worst = 0
for a in g['animations']:
    import phys; dur = phys.duration(a['name'])
    for f in (0.0, 0.31, 0.57, 0.93):
        t = dur * f; t = round(t * 30) / 30                     # exact keyframe times
        import phys; r, tr = phys.at(a['name'], t); S = skin_matrices(fk(r, (0, 0, 0), tr)); ref = skin(P[sel], Jn[sel].astype(np.uint16), Wt[sel], S)
        err = np.abs(skin_at(a, t, sel) - ref).max(); worst = max(worst, err)
    print(f"  clip {a['name']:9s} frames {len(acc(a['samplers'][0]['input']))}  duration {acc(a['samplers'][0]['input'])[-1][0]:.2f}s")
ok(worst < 2e-3, f'GLB animation evaluated with glTF rules matches the pipeline (max error {worst*1000:.3f} mm)')
# loop closure for looping clips
for nm in ('idle', 'walk', 'run', 'wave'):
    a = [x for x in g['animations'] if x['name'] == nm][0]; dur = AN.CLIPS[nm][0]
    e = np.abs(skin_at(a, 0, sel) - skin_at(a, dur, sel)).max(); ok(e < 1e-3, f'{nm} loops seamlessly (first/last frame differ by {e*1000:.3f} mm)')
