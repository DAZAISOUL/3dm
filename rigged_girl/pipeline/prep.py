# Bake the node rotation, scale to 160 cm, centre between the feet. Saves arrays + raw texture bytes.
import sys, json, struct
import numpy as np
src, out = sys.argv[1], sys.argv[2]
d = open(src, 'rb').read(); n = struct.unpack_from('<I', d, 12)[0]
g = json.loads(d[20:20+n]); base = 20 + n + 8
bv, A = g['bufferViews'], g['accessors']
def acc(i):
    a = A[i]; b = bv[a['bufferView']]; o = base + b.get('byteOffset', 0) + a.get('byteOffset', 0)
    nc = {'SCALAR':1,'VEC2':2,'VEC3':3}[a['type']]; dt = {5126:'<f4',5123:'<u2',5125:'<u4'}[a['componentType']]
    return np.frombuffer(d, dtype=dt, count=a['count']*nc, offset=o).reshape(a['count'], nc)
pr = g['meshes'][0]['primitives'][0]
P = acc(pr['attributes']['POSITION']).astype(np.float64)
N = acc(pr['attributes']['NORMAL']).astype(np.float64)
UV = acc(pr['attributes']['TEXCOORD_0']).astype(np.float32)
I = acc(pr['indices']).astype(np.uint32).ravel()
rot = lambda V: np.stack([V[:,0], -V[:,2], V[:,1]], 1)   # +90 deg about X (the node rotation)
P, N = rot(P), rot(N)
H = P[:,1].max() - P[:,1].min()
P[:,1] -= P[:,1].min()
s = 1.6 / H; P *= s
feet = P[:,1] < 0.03
P[:,0] -= 0.5*(P[feet,0].max()+P[feet,0].min()); P[:,2] -= P[feet,2].mean()
print('scale', s, 'height', P[:,1].max(), 'z range', P[:,2].min(), P[:,2].max())
np.savez(out + '/mesh.npz', P=P.astype(np.float32), N=N.astype(np.float32), UV=UV, I=I)
for k, im in enumerate(g['images']):
    b = bv[im['bufferView']]; o = base + b.get('byteOffset', 0)
    open(f'{out}/img{k}.png', 'wb').write(d[o:o+b['byteLength']])
json.dump({'materials': g['materials'], 'textures': g['textures'], 'images': [{'mimeType': i.get('mimeType'), 'name': i.get('name')} for i in g['images']], 'samplers': g.get('samplers', [])}, open(out + '/mat.json', 'w'))
