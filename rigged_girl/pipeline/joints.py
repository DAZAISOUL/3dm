# Locate joints from the mesh. Output: rigdata/joints.json  {name: [x,y,z]}
import numpy as np, json, sys
m = np.load('/home/claude/rigdata/mesh.npz'); P = m['P'].astype(np.float64)
cls = np.load('/home/claude/rigdata/cls.npy')
def slab(p, d, half=0.01, r=0.05, side=None):
    d = d / np.linalg.norm(d); w = P - p; t = w @ d
    sel = (np.abs(t) < half) & (np.linalg.norm(w, axis=1) < r)
    if side is not None: sel &= (P[:,0] * side > 0.0)
    return sel
def tube(p, d, r=0.05, half=0.01, it=4, side=None):
    p = np.array(p, float)
    for _ in range(it):
        sel = slab(p, d, half, r, side)
        if sel.sum() < 30: break
        q = P[sel].mean(0); dd = d / np.linalg.norm(d)
        p = p + ((q - p) - ((q - p) @ dd) * dd)
    return p
J = {}
for side, S in ((1, 'Left'), (-1, 'Right')):
    # legs: centroid of the half-body slice
    def leg(y, hw=0.012):
        s = (np.abs(P[:,1] - y) < hw) & (P[:,0] * side > 0) & (np.abs(P[:,0]) < 0.25)
        return P[s].mean(0)
    hip = leg(0.80); knee = leg(0.50); ank = leg(0.17)
    J[S + 'UpLeg'] = [hip[0], 0.80, hip[2]]
    J[S + 'Leg'] = [knee[0], 0.50, knee[2]]
    J[S + 'Foot'] = [ank[0], 0.17, ank[2]]
    # foot: ball and toe from boot silhouette (front-most vertices below y=0.12)
    fs = (P[:,1] < 0.12) & (P[:,0] * side > 0)
    zf = P[fs, 2].max(); J[S + 'ToeBase'] = [ank[0], 0.05, zf - 0.075]; J[S + 'Toe_End'] = [ank[0], 0.035, zf - 0.005]
    # arm: tube tracking along the guessed direction
    el = tube([side*0.285, 1.08, -0.01], np.array([side*0.1, -0.1, 0.0]) + 1e-9, r=0.05)
    wr = tube([side*0.372, 0.925, -0.04], np.array([side*0.09, -0.16, 0.0]), r=0.04)
    dire = (el - wr); dire /= np.linalg.norm(dire)
    sh = tube(el + dire * 0.17, dire, r=0.05)
    J[S + 'Shoulder'] = [side*0.05, 1.235, sh[2]]
    J[S + 'Arm'] = [sh[0], sh[1], sh[2]]; J[S + 'ForeArm'] = list(el); J[S + 'Hand'] = list(wr)
    print(S, 'shoulder', np.round(sh, 3), 'elbow', np.round(el, 3), 'wrist', np.round(wr, 3))
# spine centreline = centroid of torso slice (central |x|<0.1), skin/cloth only
def spine(y):
    s = (np.abs(P[:,1] - y) < 0.012) & (np.abs(P[:,0]) < 0.12)
    return P[s, 2].mean(), (P[s,2].min(), P[s,2].max())
for n, y in (('Hips', 0.82), ('Spine', 0.97), ('Spine1', 1.07), ('Spine2', 1.17), ('Neck', 1.245), ('Head', 1.33)):
    z, rng = spine(y); J[n] = [0.0, y, z]; print(n, y, round(z, 3), np.round(rng, 3))
J['Head_End'] = [0.0, 1.60, J['Head'][2]]
json.dump(J, open('/home/claude/rigdata/joints.json', 'w'), indent=1)
