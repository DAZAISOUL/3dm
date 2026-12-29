# Procedural clips for the rigged girl. Every clip: fn(t) -> (rots{bone: quat(w,x,y,z) local}, tr{bone: local translation offset})
import numpy as np, sys
sys.path.insert(0, '/home/claude/rig')
from pose import *
FPS = 30
X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
ID = np.array([1., 0, 0, 0])
conj = lambda q: q * np.array([1, -1, -1, -1])
qr = lambda q, v: qmat(q) @ np.asarray(v, float)
def fromto(a, b):
    a = np.asarray(a, float) / np.linalg.norm(a); b = np.asarray(b, float) / np.linalg.norm(b); d = a @ b
    if d > 0.999999: return ID.copy()
    if d < -0.999999:
        ax = np.cross(a, [1, 0, 0]); ax = ax if np.linalg.norm(ax) > 1e-6 else np.cross(a, [0, 1, 0]); return qaxis(ax, 180)
    c = np.cross(a, b); q = np.array([1 + d, *c]); return q / np.linalg.norm(q)
def ease(u): u = np.clip(u, 0, 1); return u * u * (3 - 2 * u)
def sstep(a, b, x): return ease((x - a) / (b - a))
Hh = {b['name']: np.array(b['head']) for b in B}; Tt = {b['name']: np.array(b['tail']) for b in B}
LEG = {}
for S in ('Left', 'Right'):
    up, kn, an = Hh[S + 'UpLeg'], Hh[S + 'Leg'], Hh[S + 'Foot']
    LEG[S] = dict(up=up, kn=kn, an=an, l1=np.linalg.norm(kn - up), l2=np.linalg.norm(an - kn), d1=(kn - up) / np.linalg.norm(kn - up), d2=(an - kn) / np.linalg.norm(an - kn))
LMAX = LEG['Left']['l1'] + LEG['Left']['l2']
ANK = {S: Hh[S + 'Foot'].copy() for S in LEG}            # standing ankle positions
SIDE = {'Left': 1, 'Right': -1}
CURL = {'Pinky': 20, 'Ring': 16, 'Middle': 12, 'Index': 8, 'Thumb': 6}
def fingers(rots, amt=1.0, S_=None):
    for S in ('Left', 'Right'):
        sg = -1 if S == 'Left' else 1
        for f, a in CURL.items():
            for k, m_ in ((1, 1.0), (2, 1.2), (3, 0.8)): rots[f'{S}Hand{f}{k}'] = qaxis(Z, sg * a * amt * m_)
def frame(hips_d=(0, 0, 0), hips_q=ID, root_q=ID, root_t=(0, 0, 0), ankle=None, foot=None, rots_extra=None, tr_extra=None):
    """Pose in the Root frame. ankle={Left:xyz, Right:xyz} targets, foot={Left:(yaw_deg,pitch_down_deg)}."""
    rots = {'Root': root_q, 'Hips': hips_q}; tr = {'Hips': np.asarray(hips_d, float), 'Root': np.asarray(root_t, float)}
    hip0 = Hh['Hips'] + np.asarray(hips_d, float)
    for S in ('Left', 'Right'):
        L = LEG[S]; tgt = np.asarray(ankle[S], float) if ankle else ANK[S]
        hp = hip0 + qr(hips_q, L['up'] - Hh['Hips'])
        v = tgt - hp; d = np.linalg.norm(v); d = np.clip(d, abs(L['l1'] - L['l2']) + 1e-4, (L['l1'] + L['l2']) * 0.999); u = v / np.linalg.norm(v)
        cosA = (L['l1'] ** 2 + d ** 2 - L['l2'] ** 2) / (2 * L['l1'] * d); sinA = np.sqrt(max(0, 1 - cosA ** 2))
        pole = np.array([SIDE[S] * 0.12, 0, 1.0]); pole -= (pole @ u) * u; pole /= np.linalg.norm(pole)
        knee = hp + u * cosA * L['l1'] + pole * sinA * L['l1']; ank = hp + u * d
        Ru = fromto(L['d1'], knee - hp); Rl = fromto(L['d2'], ank - knee)
        yaw, pitch = (foot[S] if foot else (0, 0)); Rf = qmul(qaxis(Y, yaw), qaxis(X, pitch))
        rots[S + 'UpLeg'] = qmul(conj(hips_q), Ru); rots[S + 'Leg'] = qmul(conj(Ru), Rl); rots[S + 'Foot'] = qmul(conj(Rl), Rf)
    fingers(rots)
    if rots_extra: rots.update(rots_extra)
    if tr_extra: tr.update(tr_extra)
    return rots, tr
def arm(S, abd=0.0, fwd=0.0, elbow=0.0, up=0.0):
    """abd: degrees toward the body (A-pose lowered); fwd: swing forward; elbow: flexion; up: raise (z-rot)."""
    sg = 1 if S == 'Left' else -1
    q = qmul(qaxis(X, -fwd), qaxis(Z, -sg * abd + sg * up))
    return {S + 'Arm': q, S + 'ForeArm': qaxis(X, -elbow)}
def smooth_min(vals, phase_samples=64):
    return vals
# ---------------- gait (walk / run) ----------------
def gait(t, T, S_cycle, stance, lift, bounce, lean, arm_amp, elbow, yaw_amp=5.0, abd=10.0):
    ph = (t / T) % 1.0; A = stance * S_cycle / 2
    ank = {}; foot = {}
    for S, off in (('Left', 0.0), ('Right', 0.5)):
        p = (ph + off) % 1.0; a0 = ANK[S]
        if p < stance:
            u = p / stance; z = a0[2] + A * (1 - 2 * u); y = a0[1]; pitch = 28 * sstep(0.72, 1.0, u) - 10 * (1 - sstep(0, 0.25, u))
        else:
            u = (p - stance) / (1 - stance); z = a0[2] - A + 2 * A * ease(u); y = a0[1] + lift * np.sin(np.pi * u) ** 0.8
            pitch = 28 * (1 - sstep(0, 0.3, u)) - 12 * sstep(0.6, 1, u)
        y += 0.14 * np.sin(np.radians(max(pitch, 0))) * (1 if p < stance else 0.3) + 0.085 * np.sin(np.radians(max(-pitch, 0)))
        ank[S] = np.array([a0[0], y, z]); foot[S] = (0, pitch)
    # pelvis height: lowest value that keeps both legs within 97% of full extension, smoothed over the cycle
    def hip_y(ph_):
        best = 1e9
        for S, off in (('Left', 0.0), ('Right', 0.5)):
            p = (ph_ + off) % 1.0; a0 = ANK[S]
            if p < stance: u = p / stance; z = a0[2] + A * (1 - 2 * u); y = a0[1] + 0.14 * np.sin(np.radians(28 * sstep(0.72, 1.0, u))) + 0.085 * np.sin(np.radians(10 * (1 - sstep(0, 0.25, u))))
            else: u = (p - stance) / (1 - stance); z = a0[2] - A + 2 * A * ease(u); y = a0[1] + lift * np.sin(np.pi * u) ** 0.8
            hx, hz = LEG[S]['up'][0], LEG[S]['up'][2]; dxz2 = (hx - a0[0]) ** 2 + (hz - z) ** 2
            best = min(best, y + np.sqrt(max((0.97 * LMAX) ** 2 - dxz2, 0.01)))
        return best
    ks = np.linspace(-0.1, 0.1, 9); yh = np.mean([hip_y((ph + k) % 1.0) for k in ks])
    yh = min(yh, LEG['Left']['up'][1]) + bounce * np.sin(4 * np.pi * (ph + 0.25))
    dy = yh - LEG['Left']['up'][1]
    c = np.cos(2 * np.pi * ph)
    hips_q = qmul(qaxis(Y, -yaw_amp * c), qaxis(X, lean * 0.4))
    ex = {'Spine1': qmul(qaxis(Y, yaw_amp * 1.2 * c), qaxis(X, lean * 0.6)), 'Spine2': qaxis(Y, yaw_amp * 0.6 * c), 'Head': qaxis(Y, -yaw_amp * 0.8 * c)}
    for S, sgn in (('Left', -1), ('Right', 1)):
        ex.update(arm(S, abd=abd, fwd=sgn * arm_amp * c, elbow=elbow + 8 * (1 + sgn * c)))
    return frame(hips_d=(0, dy, 0.0), hips_q=hips_q, ankle=ank, foot=foot, rots_extra=ex)
def walk(t): return gait(t, 1.1, 0.75, 0.60, 0.09, 0.006, 0.0, 18, 14)
def run(t): return gait(t, 0.6, 1.45, 0.38, 0.17, 0.0, 9.0, 38, 78, yaw_amp=7.0, abd=18.0)
# ---------------- idle ----------------
def idle(t):
    ph = t / 4.0 * 2 * np.pi; br = np.sin(ph)
    ex = {'Spine1': qaxis(X, 1.0 * br), 'Spine2': qaxis(X, 1.4 * br), 'Neck': qaxis(X, -0.8 * br), 'Head': qmul(qaxis(Y, 4 * np.sin(ph / 2)), qaxis(X, -0.6 * br)),
          'LeftShoulder': qaxis(Z, 0.8 * br), 'RightShoulder': qaxis(Z, -0.8 * br)}
    for S in ('Left', 'Right'): ex.update(arm(S, abd=8 + 0.8 * br, elbow=8))
    sw = np.sin(ph / 2)       # slow weight shift
    return frame(hips_d=(0.006 * sw, -0.004 * (1 - br) / 2, 0), hips_q=qaxis(Z, 1.0 * sw), rots_extra=ex)
# ---------------- wave (right arm) ----------------
def wave(t, T=2.4):
    p = (t % T) / T; raise_ = sstep(0, 0.12, p) * (1 - sstep(0.88, 1.0, p)); w = np.sin(2 * np.pi * p * 4) * raise_
    ex = {'Spine2': qaxis(Y, 4 * raise_), 'Head': qaxis(Y, -8 * raise_)}
    ex.update(arm('Left', abd=8, elbow=8)); ex.update(arm('Right', abd=0, elbow=0, up=0))
    ex['RightArm'] = qaxis(Z, 8 * (1 - raise_) - 112 * raise_)
    ex['RightForeArm'] = qaxis(Z, -(20 * raise_ + 24 * w))
    ex['RightHand'] = qaxis(Z, -12 * w)
    return frame(hips_q=ID, rots_extra=ex)
# ---------------- jump ----------------
def jump(t):
    T = 1.7; p = t
    crouch = lambda c: ((0, -0.20 * c, -0.02 * c))
    if p < 0.30: u = sstep(0, 0.30, p); c = u; air = 0; armf = -50 * u; tuck = 0
    elif p < 0.42: u = sstep(0.30, 0.42, p); c = 1 - u; air = 0; armf = -50 + 190 * u; tuck = 0
    elif p < 1.02: u = (p - 0.42) / 0.60; c = 0; air = 0.45 * 4 * u * (1 - u); armf = 140 - 40 * u; tuck = 0.11 * np.sin(np.pi * u) ** 0.7
    elif p < 1.24: u = sstep(1.02, 1.24, p); c = u; air = 0; armf = 100 - 140 * u; tuck = 0
    else: u = sstep(1.24, 1.7, p); c = 1 - u; air = 0; armf = -40 * (1 - u); tuck = 0
    ank = {S: ANK[S] + np.array([0, tuck, 0]) for S in LEG}
    ex = {'Spine1': qaxis(X, 14 * c), 'Spine2': qaxis(X, 8 * c), 'Head': qaxis(X, -10 * c)}
    for S in ('Left', 'Right'): ex.update(arm(S, abd=10, fwd=armf, elbow=10))
    return frame(hips_d=crouch(c), hips_q=qaxis(X, 8 * c), root_t=(0, air, 0), ankle=ank, foot={S: (0, 25 * min(tuck / 0.11, 1.0)) for S in LEG}, rots_extra=ex)
# ---------------- sit / stand ----------------
def sit_pose(c):
    hips_d = (0, -0.30 * c, -0.30 * c)
    ex = {'Spine1': qaxis(X, 8 * c), 'Spine2': qaxis(X, 6 * c), 'Neck': qaxis(X, -6 * c), 'Head': qaxis(X, -6 * c)}
    for S in ('Left', 'Right'): ex.update(arm(S, abd=0, fwd=22 * c, elbow=38 * c))
    return frame(hips_d=hips_d, hips_q=qaxis(X, 4 * c), rots_extra=ex)
def sit_down(t): return sit_pose(ease(t / 1.6))
def stand_up(t):
    u = ease(t / 1.6); lean = np.sin(np.pi * min(u * 1.5, 1)) * 10 if u < 0.67 else 0
    r, tr = sit_pose(1 - u); r['Spine1'] = qmul(r['Spine1'], qaxis(X, lean)); return r, tr
# ---------------- turn 180 on the spot, 45 degrees per step ----------------
def turn(t):
    STEP = 0.42; steps = [('Left', 1), ('Right', 2), ('Left', 3), ('Right', 4), ('Left', 4)]       # (swing foot, target number)
    k = min(int(t // STEP), 4); u = (t - k * STEP) / STEP
    yaw0 = 45 * min(k, 4); yaw1 = 45 * min(k + 1, 4) if k < 4 else 180; psi = yaw0 + (yaw1 - yaw0) * ease(u) if k < 4 else 180.0
    # world positions of both feet (heading, xz); start planted at standard offsets
    std = {S: np.array([ANK[S][0], ANK[S][2]]) for S in LEG}
    rot = lambda ang, v: np.array([v[0] * np.cos(np.radians(ang)) + v[1] * np.sin(np.radians(ang)), -v[0] * np.sin(np.radians(ang)) + v[1] * np.cos(np.radians(ang))])
    last = {'Left': 0, 'Right': 0}
    for j in range(k): S, n = steps[j]; last[S] = 45 * n if j < 4 else 180
    ank = {}; foot = {}
    for S in LEG:
        swinging = (steps[k][0] == S); a_old = last[S]
        a_new = (45 * steps[k][1]) if swinging else a_old
        if k == 4 and swinging: a_new = 180
        if swinging:
            w0 = rot(a_old, std[S]); w1 = rot(a_new, std[S]); w = w0 + (w1 - w0) * ease(u); y = ANK[S][1] + 0.10 * np.sin(np.pi * u); hd = a_old + (a_new - a_old) * ease(u)
        else: w = rot(a_old, std[S]); y = ANK[S][1]; hd = a_old
        loc = rot(-psi, w)      # world -> Root frame (inverse yaw)
        ank[S] = np.array([loc[0], y, loc[1]]); foot[S] = (hd - psi, 0)
    ex = {'Spine1': qaxis(Y, 6 * np.sin(np.pi * u)), 'Head': qaxis(Y, -4 * np.sin(np.pi * u))}
    for S in ('Left', 'Right'): ex.update(arm(S, abd=12, elbow=10))
    return frame(root_q=qaxis(Y, psi), hips_d=(0, -0.01, 0), ankle=ank, foot=foot, rots_extra=ex)
# ---------------- jelly test: squat-bounces, hard stop, hip shimmy, then stillness so the ring-down shows ----------------
def jelly_test(t):
    env = lambda a, b: sstep(a, a + 0.15, t) * (1 - sstep(b - 0.05, b, t))
    bnc = env(0.0, 1.8); y = -0.055 * bnc * (0.5 - 0.5 * np.cos(2 * np.pi * 2.5 * t))
    sh = env(2.1, 3.5); ang = np.sin(2 * np.pi * 2.0 * (t - 2.1)) * sh
    ex = {'Spine1': qaxis(Y, -6 * ang), 'Spine2': qaxis(Y, -5 * ang), 'Head': qaxis(Y, 6 * ang)}
    for S in ('Left', 'Right'): ex.update(arm(S, abd=10, fwd=8 * bnc, elbow=12))
    return frame(hips_d=(0.012 * ang, y, 0), hips_q=qmul(qaxis(Y, 14 * ang), qaxis(Z, 5 * ang)), rots_extra=ex)
CLIPS = {'jelly_test': (4.0, jelly_test), 'idle': (4.0, idle), 'walk': (1.1, walk), 'run': (0.6, run), 'jump': (1.7, jump), 'turn': (2.1, turn), 'sit_down': (1.6, sit_down), 'stand_up': (1.6, stand_up), 'wave': (2.4, wave)}
