// Verlet spring bones for hair / veil / trains / necklace (three.js).
// Bone naming: <prefix>_<lock>_<index>, e.g. hair_backL_0, veil_c_3, train_R_5.
// The pose at setup() is the rest pose. Call update() AFTER any AnimationMixer.
import * as THREE from 'three';

// stiffness: pull to rest | drag: damping 0..1 | gravity: m/s | radius: metres
const PRESETS = {
  hair:  { stiffness: 1.2, drag: 0.45, gravity: 0.35, radius: 0.012 },
  veil:  { stiffness: 0.8, drag: 0.55, gravity: 0.50, radius: 0.015 },
  train: { stiffness: 0.5, drag: 0.55, gravity: 0.70, radius: 0.020 },
  neck:  { stiffness: 0.6, drag: 0.50, gravity: 0.90, radius: 0.006 },
};

// Capsules between two skeleton bones. off = offset of point b in bone b's space, metres.
const CAPSULES = [
  { a: 'Head',     b: 'Head',         r: 0.095, off: [0, 0.08, 0] },
  { a: 'Neck',     b: 'Head',         r: 0.055 },
  { a: 'Spine2',   b: 'Neck',         r: 0.110 },
  { a: 'Hips',     b: 'Spine2',       r: 0.105 },
  { a: 'LeftArm',  b: 'LeftForeArm',  r: 0.045 },
  { a: 'RightArm', b: 'RightForeArm', r: 0.045 },
  { a: 'LeftUpLeg',  b: 'LeftLeg',    r: 0.075 },
  { a: 'RightUpLeg', b: 'RightLeg',   r: 0.075 },
];

const STEP = 1 / 60;
const v = Array.from({ length: 6 }, () => new THREE.Vector3());
const q = [new THREE.Quaternion(), new THREE.Quaternion()];

const worldPos = (o, out) => out.setFromMatrixPosition(o.matrixWorld);
const worldQuat = (o, out) => { o.matrixWorld.decompose(v[4], out, v[5]); return out; };
const key = name => name.replace(/^mixamorig:?/i, '').toLowerCase();

export function createSpringBones(root) {
  root.updateWorldMatrix(true, true);

  const bones = new Map();
  const joints = [];
  root.traverse(o => {
    if (!o.isBone) return;
    bones.set(key(o.name), o);
    const m = /^(hair|veil|train|neck)_(.+)_(\d+)$/i.exec(o.name);
    if (!m) return; // traverse() is parent-first, so chains simulate root -> tip

    const head = worldPos(o, new THREE.Vector3());
    const child = o.children.find(c => c.isBone);
    let axis, tail;
    if (child) {
      axis = child.position.clone().normalize();
      tail = worldPos(child, new THREE.Vector3());
    } else {
      // leaf: extend the direction coming from the parent by the same length
      const dir = head.clone().sub(worldPos(o.parent, new THREE.Vector3()));
      tail = head.clone().add(dir);
      axis = o.worldToLocal(tail.clone()).normalize();
    }
    const length = head.distanceTo(tail);
    if (length < 1e-5) return;

    joints.push({
      bone: o, axis, length, cfg: PRESETS[m[1].toLowerCase()],
      rest: o.quaternion.clone(), cur: tail.clone(), prev: tail.clone(),
    });
  });

  const capsules = [];
  for (const c of CAPSULES) {
    const a = bones.get(c.a.toLowerCase()), b = bones.get(c.b.toLowerCase());
    if (!a || !b) { console.warn('springbones: missing collider bone', c.a, c.b); continue; }
    capsules.push({ a, b, r: c.r, off: new THREE.Vector3(...(c.off || [0, 0, 0])),
      p0: new THREE.Vector3(), p1: new THREE.Vector3() });
  }

  const head = new THREE.Vector3(), next = new THREE.Vector3(), restDir = new THREE.Vector3();
  const frame = new THREE.Quaternion();

  function collide(j) {
    for (const c of capsules) {
      const seg = v[0].subVectors(c.p1, c.p0);
      const t = THREE.MathUtils.clamp(v[1].subVectors(next, c.p0).dot(seg) / (seg.lengthSq() || 1), 0, 1);
      const closest = v[2].copy(c.p0).addScaledVector(seg, t);
      const min = c.r + j.cfg.radius;
      const d = v[3].subVectors(next, closest);
      const len = d.length();
      if (len >= min || len < 1e-6) continue;
      next.copy(closest).addScaledVector(d, min / len);
      next.sub(head).setLength(j.length).add(head);
    }
  }

  function step() {
    root.updateWorldMatrix(true, true);
    for (const c of capsules) {
      worldPos(c.a, c.p0);
      worldPos(c.b, c.p1).add(v[0].copy(c.off).applyQuaternion(worldQuat(c.b, q[0])));
    }
    for (const j of joints) {
      const b = j.bone;
      b.parent.updateWorldMatrix(false, false);
      b.updateWorldMatrix(false, false);
      worldPos(b, head);
      worldQuat(b.parent, frame).multiply(j.rest); // world rotation at rest
      restDir.copy(j.axis).applyQuaternion(frame);

      next.copy(j.cur)
        .addScaledVector(v[0].subVectors(j.cur, j.prev), 1 - j.cfg.drag)
        .addScaledVector(restDir, j.cfg.stiffness * STEP);
      next.y -= j.cfg.gravity * STEP;
      next.sub(head).setLength(j.length).add(head);
      collide(j);

      j.prev.copy(j.cur);
      j.cur.copy(next);

      const local = v[0].subVectors(next, head).applyQuaternion(q[1].copy(frame).invert()).normalize();
      b.quaternion.copy(j.rest).multiply(q[0].setFromUnitVectors(j.axis, local));
      b.updateWorldMatrix(false, false);
    }
  }

  let acc = 0;
  return {
    count: joints.length,
    update(dt) {
      acc = Math.min(acc + dt, STEP * 5); // no explosion after a tab stall
      while (acc >= STEP) { step(); acc -= STEP; }
    },
    reset() { // call after teleporting the character
      for (const j of joints) j.bone.quaternion.copy(j.rest);
      root.updateWorldMatrix(true, true);
      for (const j of joints) {
        j.cur.copy(j.axis).multiplyScalar(j.length)
          .applyQuaternion(worldQuat(j.bone, q[0])).add(worldPos(j.bone, v[0]));
        j.prev.copy(j.cur);
      }
      acc = 0;
    },
  };
}
