# Secondary motion baked into every clip: hair-chain springs (rotations) + soft-tissue springs (translations).
import numpy as np, sys
sys.path.insert(0, '/home/claude/rig')
from pose import *; import anim
FPS = anim.FPS; SUB = 4; DT = 1.0 / (FPS * SUB)
LOOPS = ('idle', 'walk', 'run', 'wave')
HAIR = [n for n in names if n.startswith('hair_')]
CH = {}
for n in HAIR: CH.setdefault(n.split('_')[1], []).append(n)
for s in CH: CH[s].sort()
Hh = {b['name']: np.array(b['head']) for b in B}; Tt = {b['name']: np.array(b['tail']) for b in B}
E_ = {n: (Tt[n] - Hh[n]) / np.linalg.norm(Tt[n] - Hh[n]) for n in HAIR}; L_ = {n: np.linalg.norm(Tt[n] - Hh[n]) for n in HAIR}
SOFT = {  # name: (freq Hz, damping ratio, max offset m)
    'soft_bust_L': (3.0, 0.16, 0.040), 'soft_bust_R': (3.0, 0.16, 0.040),
    'soft_glute_L': (2.7, 0.20, 0.035), 'soft_glute_R': (2.7, 0.20, 0.035),
    'soft_thigh_L': (3.2, 0.28, 0.025), 'soft_thigh_R': (3.2, 0.28, 0.025)}
GRAV = np.array([0, -9.8, 0.0]); MAXANG = np.radians(40)
class Sim:
    def __init__(s):
        s.hx = {n: Hh[n] + (Tt[n] - Hh[n]) for n in HAIR}; s.hp = dict(s.hx)      # hair tail positions (cur, prev)
        s.sp = {}; s.sv = {}; s.prev_anchor = {}; s.first = True
    def step(s, rots, tr):
        Wm = fk(rots, (0, 0, 0), tr); out_r = dict(rots); out_t = dict(tr)
        if s.first:
            s.hx = {n: Wm[idx[n]][:3, :3] @ (Tt[n] - Hh[n]) + Wm[idx[n]][:3, 3] for n in HAIR}; s.hp = dict(s.hx)
            for n in SOFT: s.sp[n] = Wm[idx[n]][:3, 3].copy(); s.sv[n] = np.zeros(3); s.prev_anchor[n] = s.sp[n].copy()
            s.first = False
        # hair: verlet + spring-to-rest + length constraint + cone limit, chain by chain, root attached to Head
        Rh = Wm[idx['Head']][:3, :3]
        for ch, bones in CH.items():
            for sub in range(SUB):
                Rp = Rh; hd = Wm[idx[bones[0]]][:3, 3]
                for n in bones:
                    d0 = Rp @ E_[n]; tgt = hd + d0 * L_[n]; x = s.hx[n]; v = (x - s.hp[n]) * 0.93
                    xn = x + v + GRAV * DT * DT * 0.6; xn += (tgt - xn) * 0.06
                    dv = xn - hd; dv /= np.linalg.norm(dv)
                    c = np.clip(dv @ d0, -1, 1)
                    if np.arccos(c) > MAXANG:
                        ax = dv - c * d0; ax /= max(np.linalg.norm(ax), 1e-9); dv = np.cos(MAXANG) * d0 + np.sin(MAXANG) * ax
                    xn = hd + dv * L_[n]; s.hp[n] = x; s.hx[n] = xn; hd = xn
                    Rp = Rp @ qmat(anim.fromto(E_[n], Rp.T @ dv))
            Rp = Rh; hd = Wm[idx[bones[0]]][:3, 3]
            for n in bones:
                dv = (s.hx[n] - hd) / L_[n]; q = anim.fromto(E_[n], Rp.T @ dv); out_r[n] = q; Rp = Rp @ qmat(q); hd = s.hx[n]
        # soft tissue: damped spring pulling a lagging mass toward its animated anchor
        for n, (f, z, lim) in SOFT.items():
            a = Wm[idx[n]][:3, 3]; va = (a - s.prev_anchor[n]) * FPS; s.prev_anchor[n] = a.copy(); w_ = 2 * np.pi * f
            p, v = s.sp[n], s.sv[n]
            for sub in range(SUB):
                acc = w_ * w_ * (a - p) - 2 * z * w_ * (v - va); v = v + acc * DT; p = p + v * DT
            off = p - a; nn = np.linalg.norm(off)
            if nn > lim: off *= lim / nn; p = a + off
            s.sp[n], s.sv[n] = p, v
            out_t[n] = Wm[par[idx[n]]][:3, :3].T @ off
        return out_r, out_t
_cache = {}
def baked(clip):
    if clip in _cache: return _cache[clip]
    dur, fn = anim.CLIPS[clip]; nf = int(round(dur * FPS)); sim = Sim(); r0, t0 = fn(0.0)
    for _ in range(60): sim.step(r0, t0)                    # settle at the first pose
    if clip in LOOPS:
        for c in range(6):
            for f in range(nf): sim.step(*fn(f / FPS))
    frames = []
    for f in range(nf + 1): frames.append(sim.step(*fn(f / FPS)))
    if clip in LOOPS: frames[nf] = frames[0]
    _cache[clip] = frames; return frames
def at(clip, t):
    fr = baked(clip); f = int(round(t * FPS)); f = min(max(f, 0), len(fr) - 1); return fr[f]
if __name__ == '__main__':
    import time
    for c in anim.CLIPS:
        t0 = time.time(); fr = baked(c)
        mx = max(np.linalg.norm(t[n]) for r, t in fr for n in SOFT)
        hr = max(np.degrees(2 * np.arccos(min(1, abs(r[n][0])))) for r, t in fr for n in HAIR)
        print(c, len(fr), 'frames  max soft offset %.1f mm  max hair bone angle %.1f deg  %.1fs' % (mx * 1000, hr, time.time() - t0))
