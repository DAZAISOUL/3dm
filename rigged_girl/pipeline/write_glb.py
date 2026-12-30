import numpy as np, json, struct, sys
sys.path.insert(0, '/home/claude/rig')
from pose import B, names, idx, par, head, loc
import anim, phys
OUT = sys.argv[1]
m = np.load('/home/claude/rigdata/mesh.npz'); P, N, UV, I = m['P'], m['N'], m['UV'], m['I']
w = np.load('/home/claude/rigdata/weights.npz'); J, Wt = w['joints'].astype(np.uint16), w['weights'].astype(np.float32)
Wt /= np.maximum(Wt.sum(1, keepdims=True), 1e-9)
mat = json.load(open('/home/claude/rigdata/mat.json'))
blob = bytearray(); views = []; accs = []
def add_view(data, target=None):
    while len(blob) % 4: blob.append(0)
    views.append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': len(data), **({'target': target} if target else {})}); blob.extend(data); return len(views) - 1
def add_acc(arr, ctype, atype, target=None, minmax=False, normalized=False):
    arr = np.ascontiguousarray(arr); bv = add_view(arr.tobytes(), target)
    a = {'bufferView': bv, 'componentType': ctype, 'count': int(arr.shape[0]), 'type': atype}
    if minmax: a['min'] = arr.reshape(len(arr), -1).min(0).astype(float).tolist(); a['max'] = arr.reshape(len(arr), -1).max(0).astype(float).tolist()
    if normalized: a['normalized'] = True
    accs.append(a); return len(accs) - 1
FL, UB, UI = 5126, 5123, 5125
a_pos = add_acc(P.astype('<f4'), FL, 'VEC3', 34962, True); a_nrm = add_acc(N.astype('<f4'), FL, 'VEC3', 34962)
a_uv = add_acc(UV.astype('<f4'), FL, 'VEC2', 34962); a_j = add_acc(J, UB, 'VEC4', 34962); a_w = add_acc(Wt.astype('<f4'), FL, 'VEC4', 34962)
a_idx = add_acc(I.astype('<u4'), UI, 'SCALAR', 34963)
ibm = np.zeros((len(B), 4, 4), np.float32)
for i in range(len(B)): ibm[i] = np.eye(4); ibm[i][:3, 3] = -head[i]
a_ibm = add_acc(np.ascontiguousarray(ibm.transpose(0, 2, 1)).reshape(len(B), 16), FL, 'MAT4')       # column-major
img_views = []
for k in range(3): img_views.append(add_view(open(f'/home/claude/rigdata/img{k}.png', 'rb').read()))
nodes = []
for i, b in enumerate(B):
    nd = {'name': b['name'], 'translation': [float(x) for x in loc[i]]}
    ch = [j for j in range(len(B)) if par[j] == i]
    if ch: nd['children'] = ch
    nodes.append(nd)
mesh_node = len(nodes); nodes.append({'name': 'Body', 'mesh': 0, 'skin': 0})
animations = []
for cname, (dur, fn) in anim.CLIPS.items():
    nf = len(phys.baked(cname)) - 1; times = np.arange(nf + 1) / anim.FPS
    rots = {n_: np.zeros((nf + 1, 4)) for n_ in names}; trs = {}; 
    for f, t in enumerate(times):
        r, tr = phys.baked(cname)[f]
        for n_ in names: rots[n_][f] = r.get(n_, anim.ID)
        for n_, v in tr.items():
            if np.linalg.norm(v) > 1e-9 or n_ in trs:
                trs.setdefault(n_, np.zeros((nf + 1, 3)))[f] = v
    a_t = add_acc(times.astype('<f4'), FL, 'SCALAR', None, True)
    samplers, channels = [], []
    for n_ in names:
        q = rots[n_]
        for f in range(1, len(q)):
            if q[f] @ q[f - 1] < 0: q[f] = -q[f]
        if np.abs(q - anim.ID).max() > 1e-6:
            out = np.stack([q[:, 1], q[:, 2], q[:, 3], q[:, 0]], 1).astype('<f4')      # glTF wants x,y,z,w
            samplers.append({'input': a_t, 'output': add_acc(out, FL, 'VEC4'), 'interpolation': 'LINEAR'})
            channels.append({'sampler': len(samplers) - 1, 'target': {'node': idx[n_], 'path': 'rotation'}})
    for n_, v in trs.items():
        out = (loc[idx[n_]][None] + v).astype('<f4')
        samplers.append({'input': a_t, 'output': add_acc(out, FL, 'VEC3'), 'interpolation': 'LINEAR'})
        channels.append({'sampler': len(samplers) - 1, 'target': {'node': idx[n_], 'path': 'translation'}})
    animations.append({'name': cname, 'samplers': samplers, 'channels': channels})
    print(cname, nf + 1, 'frames,', len(channels), 'channels')
g = {'asset': {'version': '2.0', 'generator': 'amr rig pipeline (numpy)', 'extras': {'height_cm': 160, 'facing': '+Z', 'left_side': '+X', 'units': 'metres'}},
     'extensionsUsed': ['KHR_materials_specular'], 'scene': 0, 'scenes': [{'name': 'Scene', 'nodes': [0, mesh_node]}], 'nodes': nodes,
     'skins': [{'name': 'Armature', 'joints': list(range(len(B))), 'skeleton': 0, 'inverseBindMatrices': a_ibm}],
     'meshes': [{'name': 'Body', 'primitives': [{'attributes': {'POSITION': a_pos, 'NORMAL': a_nrm, 'TEXCOORD_0': a_uv, 'JOINTS_0': a_j, 'WEIGHTS_0': a_w}, 'indices': a_idx, 'material': 0, 'mode': 4}]}],
     'materials': mat['materials'], 'textures': mat['textures'], 'samplers': mat['samplers'],
     'images': [{'bufferView': v, 'mimeType': 'image/png', 'name': im['name']} for v, im in zip(img_views, mat['images'])],
     'animations': animations, 'accessors': accs, 'bufferViews': views, 'buffers': [{'byteLength': len(blob)}]}
js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
while len(blob) % 4: blob.append(0)
with open(OUT, 'wb') as f:
    f.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(js) + 8 + len(blob))); f.write(struct.pack('<I4s', len(js), b'JSON')); f.write(js)
    f.write(struct.pack('<I4s', len(blob), b'BIN\0')); f.write(blob)
print('wrote', OUT, (12 + 16 + len(js) + len(blob)) / 1e6, 'MB')
