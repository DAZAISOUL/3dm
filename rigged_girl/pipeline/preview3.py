import numpy as np, sys, os
sys.path.insert(0, '/home/claude/rig')
from pose import *; import anim
from PIL import Image, ImageDraw, ImageFont
from multiprocessing import Pool
W, H = 640, 960; YMIN, YMAX = -0.12, 2.1; SC = (H - 1) / (YMAX - YMIN)
m = np.load('/home/claude/rigdata/mesh.npz'); P = m['P'].astype(np.float64); N = m['N'].astype(np.float64); C = np.load('/home/claude/rigdata/vcol.npy')
w = np.load('/home/claude/rigdata/weights.npz'); J, Wt = w['joints'], w['weights']
IT = m['I'].reshape(-1, 3).astype(np.int64); sel = np.arange(0, len(P), 1); P, N, C, J, Wt = P[sel], N[sel], C[sel].astype(np.float32), J[sel], Wt[sel]
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 30); small = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 20)
def render(job):
    k, clip, t, yaw, label = job
    import phys; r, tr = phys.at(clip, t); S = skin_matrices(fk(r, (0, 0, 0), tr))
    Q = np.zeros_like(P); Nn = np.zeros_like(P)
    for i in range(4):
        M = S[J[:, i]]; Q += Wt[:, i:i+1] * (np.einsum('nij,nj->ni', M[:, :3, :3], P) + M[:, :3, 3]); Nn += Wt[:, i:i+1] * np.einsum('nij,nj->ni', M[:, :3, :3], N)
    Nn /= np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-9)
    Q0 = Q.copy()
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    Rm = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]); Q = Q @ Rm.T; Nn = Nn @ Rm.T
    L = np.array([-0.45, 0.55, 0.70]); L /= np.linalg.norm(L); lam = np.clip(Nn @ L, 0, 1); rim = np.clip(1 - Nn[:, 2], 0, 1) ** 3 * 0.25
    col = np.clip(C * (0.38 + 0.80 * lam[:, None]) + 255 * rim[:, None] * 0.35, 0, 255).astype(np.uint8)
    img = np.zeros((H, W, 3), np.float32); yy = np.linspace(0, 1, H)[:, None, None]; img[:] = (34 + 16 * (1 - yy)) * np.array([1, 0.95, 1.1])
    img = img.astype(np.uint8)
    # adaptive splat: points whose surrounding edges got stretched are drawn bigger, so stretched skin stays closed
    e = np.concatenate([IT[:, [0, 1]], IT[:, [1, 2]], IT[:, [2, 0]]]); r0 = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1); r1 = np.linalg.norm(Q0[e[:, 0]] - Q0[e[:, 1]], axis=1)
    okE = r0 > 2e-4; rat = np.where(okE, r1 / np.maximum(r0, 1e-9), 1.0); sv = np.bincount(e[:, 0], rat, len(P)) / np.maximum(np.bincount(e[:, 0], minlength=len(P)), 1)
    rad = np.where(sv < 1.6, 1, np.where(sv < 3.0, 2, 3))
    vis = Nn[:, 2] > -0.15; px = (Q[:, 0] * SC + W / 2).astype(int); py = ((YMAX - Q[:, 1]) * SC).astype(int)
    XS, YS, CS, ZS = [], [], [], []
    for rr in (1, 2, 3):
        g = np.where(vis & (rad == rr))[0]
        if not len(g): continue
        o = np.array([(dx, dy) for dx in range(-rr, rr + 1) for dy in range(-rr, rr + 1)])
        XS.append((px[g][:, None] + o[None, :, 0]).ravel()); YS.append((py[g][:, None] + o[None, :, 1]).ravel()); CS.append(np.repeat(col[g], len(o), axis=0)); ZS.append(np.repeat(Q[g, 2], len(o)))
    qx = np.concatenate(XS); qy = np.concatenate(YS); cc = np.concatenate(CS); zz = np.concatenate(ZS); od = np.argsort(zz); qx, qy, cc = qx[od], qy[od], cc[od]
    ok = (qx >= 0) & (qx < W) & (qy >= 0) & (qy < H); img[qy[ok], qx[ok]] = cc[ok]      # far to near, near wins
    pil = Image.fromarray(img); d = ImageDraw.Draw(pil)
    gy = int((YMAX - 0) * SC); h = Q[:, 1].min()
    d.text((24, 20), label, font=font, fill=(240, 236, 232)); d.text((24, 60), 'physics: 160 jelly bones + hair baked | software render 15 fps', font=small, fill=(150, 150, 160))
    pil.save(f'/home/claude/preview/frames3/f{k:04d}.png'); return k
jobs = []
def add(clip, ts, yaw, label):
    for t in ts: jobs.append((len(jobs), clip, t, yaw(t) if callable(yaw) else yaw, label))
fr = lambda dur, n=None: [i / 15 for i in range(int(round(dur * 15)) + 1)]
add('jelly_test', [i / 15 for i in range(0, 61)], 90, 'jelly test: bounce, stop, shimmy (side)')
add('jelly_test', [i / 15 for i in range(0, 61)], 28, 'jelly test: bounce, stop, shimmy (3/4)')
add('idle', [i / 15 for i in range(0, 37)], lambda t: t / 2.4 * 360, 'turntable (idle pose)')
add('idle', [i / 15 for i in range(0, 61)], 28, 'idle: breathing')
add('walk', [(i / 15) % 1.1 for i in range(0, 50)], 28, 'walk')
add('run', [(i / 15) % 0.6 for i in range(0, 40)], 28, 'run')
add('walk', [(i / 15) % 1.1 for i in range(0, 33)], 90, 'walk (side view)')
add('run', [(i / 15) % 0.6 for i in range(0, 30)], 90, 'run (side view)')
add('jump', [min(i / 15, anim.CLIPS['jump'][0]) for i in range(int(anim.CLIPS['jump'][0] * 15) + 1)], 90, 'jump (side view)')
for cl, lab in (('jump', 'jump'), ('turn', 'turn 180'), ('sit_down', 'sit down'), ('stand_up', 'stand up')): add(cl, [min(i / 15, anim.CLIPS[cl][0]) for i in range(int(anim.CLIPS[cl][0] * 15) + 1)], 28, lab)
add('wave', [(i / 15) % 2.4 for i in range(0, 37)], 15, 'wave')
if __name__ == '__main__':
    print(len(jobs), 'frames', flush=True)
    with Pool(2) as p:
        for k in p.imap_unordered(render, jobs): 
            if k % 20 == 0: print(k, flush=True)
    print('DONE', flush=True)
