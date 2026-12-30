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
SN = [n for n in names if n.startswith('soft_')]; SI = np.array([idx[n] for n in SN]); META = np.load('/home/claude/rigdata/soft_meta.npz')
SPAR = np.array([par[i] for i in SI]); NBR = META['nbr']; WS = 2 * np.pi * META['freq']; ZS = META['zeta']; LIM = META['lim']; WC = (2 * np.pi * 4.0) ** 2   # neighbour coupling
SOFT = {n: 1 for n in SN}
GAIN = 1.4
GRAV = np.array([0, -9.8, 0.0]); MAXANG = np.radians(40)
class Sim:
    def __init__(s):
        s.hx = {n: Hh[n] + (Tt[n] - Hh[n]) for n in HAIR}; s.hp = dict(s.hx)      # hair tail positions (cur, prev)
        s.sp = {}; s.sv = {}; s.prev_anchor = {}; s.first = True
    def step(s, rots, tr):
        Wm = fk(rots, (0, 0, 0), tr); out_r = dict(rots); out_t = dict(tr)
        if s.first:
            s.hx = {n: Wm[idx[n]][:3, :3] @ (Tt[n] - Hh[n]) + Wm[idx[n]][:3, 3] for n in HAIR}; s.hp = dict(s.hx)
            s.p = Wm[SI][:, :3, 3].copy(); s.v = np.zeros_like(s.p); s.pa = s.p.copy()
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
        # jelly: per-bone damped spring to the animated anchor + coupling to 5 neighbours so waves travel through the flesh
        a = Wm[SI][:, :3, 3]; va = (a - s.pa) * FPS; s.pa = a.copy(); p, v = s.p, s.v
        for sub in range(SUB):
            off = p - a; nm = off[NBR].mean(1); vm = v[NBR].mean(1)
            acc = (WS ** 2)[:, None] * (a - p) - (2 * ZS * WS)[:, None] * (v - va) + WC * (nm - off) + 10.0 * (vm - v)
            v = v + acc * DT; p = p + v * DT
        off = p - a; nn = np.linalg.norm(off, axis=1); k = np.minimum(1, 2.5 * LIM / np.maximum(nn, 1e-9)); off *= k[:, None]; p = a + off; s.p, s.v = p, v   # state only guarded against blow-up
        off = 0.7 * off + 0.3 * off[NBR].mean(1)                      # smooth the displacement field so neighbouring bones never shear apart
        nn = np.maximum(np.linalg.norm(off, axis=1), 1e-9); off = off * (LIM * np.tanh(GAIN * nn / LIM) / nn)[:, None]   # soft saturation keeps the motion alive instead of pinning at a hard limit
        loc_off = np.einsum('nji,nj->ni', Wm[SPAR][:, :3, :3], off)
        for i, n in enumerate(SN): out_t[n] = loc_off[i]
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
        mx = max(np.linalg.norm(t[n]) for r, t in fr for n in SN)
        hr = max(np.degrees(2 * np.arccos(min(1, abs(r[n][0])))) for r, t in fr for n in HAIR)
        print(c, len(fr), 'frames  max soft offset %.1f mm  max hair bone angle %.1f deg  %.1fs' % (mx * 1000, hr, time.time() - t0))
