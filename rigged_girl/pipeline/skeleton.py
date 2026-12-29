# Build the full bone list (rest pose, world positions) from joints.json + mesh. Output rigdata/skeleton.json
import numpy as np, json
J = {k: np.array(v, float) for k, v in json.load(open('/home/claude/rigdata/joints.json')).items()}
m = np.load('/home/claude/rigdata/mesh.npz'); P = m['P'].astype(np.float64); cls = np.load('/home/claude/rigdata/cls.npy')
for n in ('Hips', 'Spine', 'Spine1', 'Spine2', 'Neck'): J[n][2] = 0.0     # spine sits inside the torso, not at the bust centroid
J['Head'][2] = 0.02; J['Head_End'][2] = 0.02
bones = []   # (name, parent, head xyz, tail xyz, radius)
def add(name, parent, head, tail, r): bones.append(dict(name=name, parent=parent, head=list(map(float, head)), tail=list(map(float, tail)), r=r))
add('Root', None, [0, 0, 0], [0, 0.05, 0], 0.01)
add('Hips', 'Root', J['Hips'], J['Spine'], 0.19)
add('Spine', 'Hips', J['Spine'], J['Spine1'], 0.13)
add('Spine1', 'Spine', J['Spine1'], J['Spine2'], 0.17)
add('Spine2', 'Spine1', J['Spine2'], J['Neck'], 0.17)
add('Neck', 'Spine2', J['Neck'], J['Head'], 0.07)
add('Head', 'Neck', J['Head'], J['Head_End'], 0.13)
FING = {  # name: (z at tip, t_mcp, t_tip)
    'Pinky': (-0.105, 0.070, 0.135), 'Ring': (-0.088, 0.075, 0.150), 'Middle': (-0.070, 0.078, 0.160),
    'Index': (-0.052, 0.076, 0.150), 'Thumb': (-0.022, 0.030, 0.115)}
for side, S in ((1, 'Left'), (-1, 'Right')):
    add(S + 'Shoulder', 'Spine2', J[S+'Shoulder'], J[S+'Arm'], 0.07)
    add(S + 'Arm', S + 'Shoulder', J[S+'Arm'], J[S+'ForeArm'], 0.05)
    add(S + 'ForeArm', S + 'Arm', J[S+'ForeArm'], J[S+'Hand'], 0.04)
    wr = J[S+'Hand']; hv = P[(P[:,0]*side > 0.30) & (P[:,1] < wr[1] - 0.005)]
    proj = (hv[:, :2] - wr[:2]) @ np.array([side*0.64, -0.77]); tipv = hv[proj > np.percentile(proj, 99)]
    a = np.array([tipv[:,0].mean() - wr[0], tipv[:,1].mean() - wr[1], 0.0]); a /= np.linalg.norm(a)
    add(S + 'Hand', S + 'ForeArm', wr, wr + a * 0.07, 0.06)
    for f, (zt, t0, t1) in FING.items():
        prev = S + 'Hand'; ts = [t0, t0 + 0.45*(t1-t0), t0 + 0.75*(t1-t0), t1]
        for k in range(3):
            h = wr + a * ts[k]; h[2] = zt; t = wr + a * ts[k+1]; t[2] = zt
            nm = f'{S}Hand{f}{k+1}'; add(nm, prev, h, t, 0.022 if f != 'Thumb' else 0.025); prev = nm
    add(S + 'UpLeg', 'Hips', J[S+'UpLeg'], J[S+'Leg'], 0.115)
    add(S + 'Leg', S + 'UpLeg', J[S+'Leg'], J[S+'Foot'], 0.075)
    add(S + 'Foot', S + 'Leg', J[S+'Foot'], J[S+'ToeBase'], 0.075)
    add(S + 'ToeBase', S + 'Foot', J[S+'ToeBase'], J[S+'Toe_End'], 0.06)
# hair chains: 12 sectors around the head, 3 bones each, positions from the hair shell
pend = (P[:,1] < 1.40) & (P[:,2] > 0.08) & (np.abs(P[:,0]) < 0.05)     # cross pendant, not hair
hair = (cls == 2) & (P[:,1] > 1.27) & (P[:,1] < 1.62) & ~pend
hc = np.array([0.0, 0.0, 0.02]); az = np.arctan2(P[:,0] - hc[0], P[:,2] - hc[2])
NS = 12
chains = []
for s in range(NS):
    a0 = -np.pi + s * 2*np.pi / NS; sec = hair & (((az - a0 + np.pi) % (2*np.pi)) - np.pi < np.pi / NS) & (((az - a0 + np.pi) % (2*np.pi)) - np.pi > -np.pi / NS)
    ymin = np.percentile(P[sec, 1], 1); ymin = max(ymin, 1.40) if s == 6 else ymin; top = 1.50; ys = np.linspace(top, ymin, 4)[:3]
    pts = []
    for y in ys:
        q = sec & (np.abs(P[:,1] - y) < 0.012); pts.append(P[q].mean(0) if q.sum() > 20 else None)
    # tip point
    q = sec & (P[:,1] < ymin + 0.012) & (P[:,1] > ymin - 0.03); tip = P[q].mean(0) if q.sum() > 20 else None
    pts = [p for p in pts]
    last = [p for p in pts if p is not None][-1]
    tip = tip if tip is not None else last + np.array([0, -0.03, 0.0])
    pts = [p if p is not None else tip for p in pts]; pts.append(tip)
    prev = 'Head'
    for k in range(3):
        nm = f'hair_{s:02d}_{k}'; add(nm, prev, pts[k], pts[k+1], 0.035); prev = nm
    chains.append((s, round(float(np.degrees(a0)), 0), float(ymin)))
print('hair chains (sector, azimuth deg, lowest y):', chains)
json.dump(bones, open('/home/claude/rigdata/skeleton.json', 'w'), indent=1)
print(len(bones), 'bones')
