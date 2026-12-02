import * as THREE from 'three';
import { WATER_Y, patchCaustics } from './water.js';

export const CYCLE = 26;
export const SPLASH_T = 7.45; // hands break the surface here (measured from the dive clip)
const LAND_T = 7.65; // end of the flight arc, root ~0.75 m under
const STAND = new THREE.Vector3(2.88, 4.351, 0.15);
const ENTRY = new THREE.Vector3(0.4, 3.05, 1.5);
const ANCHORS = [new THREE.Vector3(-1.75, 7.859, 0.1), new THREE.Vector3(0.65, 7.732, 0.1)]; // scene-contract v3
const SEAT = new THREE.Vector3(-0.55, 4.35, 0.1);
const SWING_AMP = THREE.MathUtils.degToRad(25);
const SWING_PERIOD = 3.6;
const UP = new THREE.Vector3(0, 1, 0);

// Swim route (XZ) from just past the dive entry, one loop round the open pool, then out to the right-hand steps.
const SWIM_ROUTE = new THREE.CatmullRomCurve3([
  [-0.39, 1.93], [-1.3, 1.55], [-1.25, 0.8], [-0.1, 0.7], [1.2, 0.95], [1.62, 2.0], [1.0, 2.85], [-0.2, 2.7],
  [-1.4, 2.85], [-1.3, 3.45], [0.1, 3.55], [1.6, 3.75], [2.6, 3.95], [3.1, 3.7],
].map(([x, z]) => new THREE.Vector3(x, 0, z)), false, 'centripetal');
const SWIM_T0 = 8.2, SWIM_T1 = 22.4;
// What the water close-up must keep in frame: the diver standing on the ledge (head ~1.7 m up), the entry and the swim loop.
const routeBox = new THREE.Box3().setFromPoints(SWIM_ROUTE.getPoints(64));
export const WATER_FRAME = [STAND, STAND.clone().setY(STAND.y + 1.7), ENTRY,
  ...[[routeBox.min.x, routeBox.min.z], [routeBox.max.x, routeBox.min.z], [routeBox.min.x, routeBox.max.z], [routeBox.max.x, routeBox.max.z]]
    .map(([x, z]) => new THREE.Vector3(x, WATER_Y, z))];
const EXIT_X = 2.95;
const EXIT_STEPS = [[2.45, 2.5], [1.9, 3.1], [1.3, 3.87], [0.75, 4.35]]; // (z, tread y) climbing out to the ledge

const smooth = (a, b, x) => THREE.MathUtils.smoothstep(x, a, b);
const lerp = THREE.MathUtils.lerp;

function yawTo(dx, dz) { return Math.atan2(dx, dz); }

// Scale to a target height, stop root motion drifting in XZ, and work out which way the rig faces.
function prepCharacter(gltf, height) {
  const root = gltf.scene;
  let skinned;
  root.traverse((o) => {
    if (!o.isMesh) return;
    skinned = o;
    o.castShadow = o.receiveShadow = true;
    o.frustumCulled = false;
    o.material.metalness = 0;
    o.material.roughness = 0.75;
    patchCaustics(o.material, { k: 0.3 }); // full-strength caustics blow skin out to white
  });
  skinned.geometry.computeBoundingBox();
  const bb = skinned.geometry.boundingBox;
  root.scale.setScalar(height / (bb.max.y - bb.min.y));
  for (const clip of gltf.animations) {
    for (const tr of clip.tracks) {
      if (!tr.name.endsWith('Hips.position')) continue;
      const v = tr.values;
      for (let i = 3; i < v.length; i += 3) { v[i] = v[0]; v[i + 2] = v[2]; }
    }
  }
  const holder = new THREE.Group();
  holder.add(root);
  holder.updateMatrixWorld(true);
  const bone = (n) => root.getObjectByName(`mixamorig${n}`) || root.getObjectByName(`mixamorig:${n}`);
  const l = bone('LeftUpLeg').getWorldPosition(new THREE.Vector3());
  const r = bone('RightUpLeg').getWorldPosition(new THREE.Vector3());
  const fwd = l.sub(r).cross(UP).normalize();
  const mixer = new THREE.AnimationMixer(root);
  const actions = Object.fromEntries(gltf.animations.map((c) => {
    const a = mixer.clipAction(c);
    a.play();
    a.setEffectiveWeight(0);
    return [c.name.split(':').pop(), a];
  }));
  return { holder, root, mixer, actions, hips: bone('Hips'), modelYaw: yawTo(fwd.x, fwd.z) };
}

function makeRope() {
  const m = new THREE.Mesh(new THREE.CylinderGeometry(0.017, 0.017, 1, 7, 1), new THREE.MeshStandardMaterial({ color: 0x8c7552, roughness: 0.95 }));
  m.castShadow = true;
  return m;
}
const _a = new THREE.Vector3(), _b = new THREE.Vector3();
function placeRope(rope, a, b) {
  rope.position.copy(a).add(b).multiplyScalar(0.5);
  rope.scale.set(1, a.distanceTo(b), 1);
  rope.quaternion.setFromUnitVectors(UP, _a.copy(b).sub(a).normalize());
}

function makeSplash() {
  const N = 180;
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(N * 3), 3));
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d');
  const grd = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grd.addColorStop(0, 'rgba(255,255,255,1)');
  grd.addColorStop(0.45, 'rgba(235,250,255,0.85)');
  grd.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grd;
  g.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const pts = new THREE.Points(geo, new THREE.PointsMaterial({ size: 0.11, map: tex, transparent: true, depthWrite: false, color: 0xe8fbff }));
  pts.frustumCulled = false;
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const parts = Array.from({ length: N }, () => {
    const a = rnd() * Math.PI * 2, sp = 0.4 + rnd() * 1.6, up = 1.6 + rnd() * 3.2, delay = rnd() * 0.25;
    return { vx: Math.cos(a) * sp, vz: Math.sin(a) * sp, vy: up, delay, r: rnd() * 0.12 };
  });
  let idle = false; // every particle parked below the floor: nothing to upload
  return {
    pts,
    update(age) {
      const active = age > 0 && age < 1.9; // delay <= 0.25 s + 1.6 s flight
      if (!active && idle) return;
      idle = !active;
      const p = geo.attributes.position;
      for (let i = 0; i < N; i++) {
        const q = parts[i], tau = age - q.delay;
        let y = -100, x = 0, z = 0;
        if (tau > 0 && tau < 1.6) {
          x = ENTRY.x + q.vx * tau + Math.cos(i) * q.r;
          z = ENTRY.z + q.vz * tau + Math.sin(i) * q.r;
          y = WATER_Y + q.vy * tau - 4.9 * tau * tau;
          if (y < WATER_Y - 0.02) y = -100;
        }
        p.setXYZ(i, x, y, z);
      }
      p.needsUpdate = true;
    },
  };
}

export function createCharacters(scene, gltfs, propsRoot) {
  // Bicycle: ~1.72 m long, wheels on the upper cliff, angled toward the fence.
  const bike = gltfs.bicycle.scene;
  bike.traverse((o) => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; } });
  const bb = new THREE.Box3().setFromObject(bike);
  const bsize = bb.getSize(new THREE.Vector3());
  const bikeHolder = new THREE.Group();
  bike.scale.setScalar(1.72 / Math.max(bsize.x, bsize.z));
  bike.position.y = -bb.min.y * bike.scale.y;
  bikeHolder.add(bike);
  bikeHolder.position.set(3.45, 8.308, -3.55);
  bikeHolder.rotation.set(0, (bsize.z > bsize.x ? Math.PI / 2 : 0) + 0.22, 0.07, 'YXZ');
  scene.add(bikeHolder);

  // Swing: seat and sitter rotate rigidly about the line through both branch anchors, so rope lengths never change.
  const pivot = new THREE.Group();
  pivot.position.copy(ANCHORS[0]);
  scene.add(pivot);
  const axis = ANCHORS[1].clone().sub(ANCHORS[0]).normalize();
  const seat = propsRoot.getObjectByName('SwingSeat');
  seat.removeFromParent();
  seat.position.sub(ANCHORS[0]);
  pivot.add(seat);
  const ropes = [makeRope(), makeRope()];
  ropes.forEach((r) => scene.add(r));

  const swinger = prepCharacter(gltfs.swinger, 1.55);
  const sit = swinger.actions.sit;
  sit.setEffectiveWeight(1);
  sit.time = 0;
  swinger.mixer.update(0);
  swinger.holder.rotation.y = yawTo(0, 1) - swinger.modelYaw;
  swinger.holder.updateMatrixWorld(true);
  const hipOff = swinger.hips.getWorldPosition(new THREE.Vector3());
  const hipTarget = SEAT.clone().add(new THREE.Vector3(0, 0.15, -0.07));
  swinger.holder.position.copy(hipTarget).sub(hipOff).sub(ANCHORS[0]);
  pivot.add(swinger.holder);

  // Swimmer.
  const swimmer = prepCharacter(gltfs.swimmer, 1.52);
  scene.add(swimmer.holder);
  const A = swimmer.actions;
  const splash = makeSplash();
  scene.add(splash.pts);
  const swimRootY = WATER_Y - 0.36;
  const glideEnd = SWIM_ROUTE.getPointAt(0);
  const dive = new THREE.Vector2(ENTRY.x - STAND.x, ENTRY.z - STAND.z);
  const diveYaw = yawTo(dive.x, dive.y);
  const tmp = new THREE.Vector3(), tan = new THREE.Vector3();

  function swimmerState(lt) {
    const s = { pos: new THREE.Vector3(), yaw: 0, w: { standing_relax: 0, dive: 0, swim: 0 }, tm: { standing_relax: 0, dive: 0, swim: (lt * 1.7) % A.swim.getClip().duration } };
    const standClip = A.standing_relax.getClip().duration;
    s.tm.standing_relax = (((lt - 23.4) % CYCLE) + CYCLE) % CYCLE % standClip;
    const faceLedge = yawTo(-1, 0);
    if (lt < 6.0) {
      s.pos.copy(STAND); s.yaw = lerp(faceLedge, diveYaw, smooth(4.8, 6.0, lt)); s.w.standing_relax = 1;
    } else if (lt < 6.55) {
      s.pos.copy(STAND); s.yaw = diveYaw;
      s.w.dive = 1; s.tm.dive = (lt - 6.0) / 0.55 * 0.6;
    } else if (lt < LAND_T) {
      const u = (lt - 6.55) / (LAND_T - 6.55);
      s.pos.set(lerp(STAND.x, ENTRY.x, u), lerp(STAND.y, ENTRY.y - 0.55, u) + 4 * 0.75 * u * (1 - u), lerp(STAND.z, ENTRY.z, u));
      s.yaw = diveYaw; s.w.dive = 1; s.tm.dive = 0.6 + u * 0.95;
    } else if (lt < SWIM_T0) {
      const v = (lt - LAND_T) / (SWIM_T0 - LAND_T);
      s.pos.set(lerp(ENTRY.x, glideEnd.x, v), lerp(ENTRY.y - 0.55, swimRootY, smooth(0, 1, v)) - 0.45 * Math.sin(Math.PI * v), lerp(ENTRY.z, glideEnd.z, v));
      s.yaw = diveYaw; s.w.dive = 1 - smooth(0.3, 1, v); s.w.swim = 1 - s.w.dive; s.tm.dive = 1.55;
    } else if (lt < SWIM_T1) {
      const u = (lt - SWIM_T0) / (SWIM_T1 - SWIM_T0);
      SWIM_ROUTE.getPointAt(u, tmp); SWIM_ROUTE.getTangentAt(u, tan);
      s.pos.set(tmp.x, swimRootY + 0.02 * Math.sin(lt * 3.1), tmp.z); s.yaw = yawTo(tan.x, tan.z); s.w.swim = 1;
    } else if (lt < 23.4) {
      // v3 stairs (x 2.2-3.8) step down toward +z: treads 3.86 (z 1.0-1.6), 3.10 (z~1.9), 2.50 (z 2.2-2.7), 1.72 (z 3.0-3.2), 1.05.
      const v = smooth(0, 1, (lt - SWIM_T1) / 1.0), end = SWIM_ROUTE.getPointAt(1);
      s.pos.set(lerp(end.x, EXIT_X, v), swimRootY, lerp(end.z, 3.2, v)); // over the 1.72 tread
      SWIM_ROUTE.getTangentAt(1, tan); s.yaw = lerp(yawTo(tan.x, tan.z), Math.PI, v); s.w.swim = 1;
    } else if (lt < 24.2) {
      const v = smooth(0, 1, (lt - 23.4) / 0.8);
      s.pos.set(EXIT_X, lerp(swimRootY, 2.5, v), lerp(3.2, 2.45, v)); s.yaw = Math.PI; // stand up on the submerged 2.50 tread
      s.w.standing_relax = v; s.w.swim = 1 - v;
    } else if (lt < 25.0) {
      const u = (lt - 24.2) / 0.8 * 3, k = Math.min(Math.floor(u), 2), f = smooth(0, 1, u - k); // one tread per third
      const a = EXIT_STEPS[k], b = EXIT_STEPS[k + 1];
      s.pos.set(EXIT_X, lerp(a[1], b[1], Math.min(f * 2.2, 1)) + 0.06 * Math.sin(Math.PI * f), lerp(a[0], b[0], f));
      s.yaw = Math.PI; s.w.standing_relax = 1;
    } else {
      const v = smooth(0, 1, (lt - 25.0) / 1.0), top = EXIT_STEPS[3];
      s.pos.set(lerp(EXIT_X, STAND.x, v), lerp(top[1], STAND.y, v), lerp(top[0], STAND.z, v));
      s.yaw = lerp(Math.PI, faceLedge + 2 * Math.PI * (faceLedge < 0 ? 1 : 0), v); s.w.standing_relax = 1;
    }
    return s;
  }

  // Physical forcing for the wave sim: [x, z, radius, dv] (dv in m/s^2, water.js scales by the step dt), at most 8.
  const fwd = new THREE.Vector2(), side = new THREE.Vector2();
  const pulse = (x) => Math.max(0, Math.sin(x)) ** 2;
  function waterImpulses(t) {
    const lt = ((t % CYCLE) + CYCLE) % CYCLE, out = [];
    const e = lt - SPLASH_T;
    if (e >= 0 && e < 0.12) out.push([ENTRY.x, ENTRY.z, 0.3, -38]); // entry cavity
    if (e >= 0.25 && e < 0.4) out.push([ENTRY.x, ENTRY.z, 0.16, 26]); // collapse jet
    if (lt < LAND_T || lt >= 24.2) return out;
    const st = swimmerState(lt), p = st.pos;
    fwd.set(Math.sin(st.yaw), Math.cos(st.yaw)); side.set(fwd.y, -fwd.x);
    const at = (a, b) => [p.x + fwd.x * a + side.x * b, p.z + fwd.y * a + side.y * b];
    if (lt < SWIM_T0) { out.push([...at(0, 0), 0.28, -0.6 * (1 - (lt - LAND_T) / (SWIM_T0 - LAND_T))]); return out; } // glide wake
    const sw = lt < 23.4 ? 1 : 1 - (lt - 23.4) / 0.8, ph = 2 * Math.PI * 0.8 * lt;
    out.push([...at(0.1, 0), 0.24, -0.35 * sw]); // moving body: pressure dent that sheds a Kelvin-like wake
    out.push([...at(0.75, 0.28), 0.1, -5 * pulse(ph) * sw]); // hand catches (alternate arms)
    out.push([...at(0.75, -0.28), 0.1, -5 * pulse(ph + Math.PI) * sw]);
    out.push([...at(-0.78, 0.09), 0.08, 3 * Math.sin(2 * Math.PI * 2.4 * lt) * sw]); // flutter kick
    out.push([...at(-0.78, -0.09), 0.08, -3 * Math.sin(2 * Math.PI * 2.4 * lt) * sw]);
    if (lt >= 23.4) out.push([...at(0, 0), 0.3, -2.5 * pulse(2 * Math.PI * 1.5 * lt) * (1 - sw)]); // water sheeting off while standing up
    return out;
  }

  const seatEnd = [new THREE.Vector3(-0.4, 0.03, 0), new THREE.Vector3(0.4, 0.03, 0)];
  return {
    swimmerState,
    waterImpulses,
    update(t) {
      // Swing
      pivot.quaternion.setFromAxisAngle(axis, SWING_AMP * Math.sin((2 * Math.PI * t) / SWING_PERIOD));
      pivot.updateMatrixWorld(true);
      seatEnd.forEach((e, i) => placeRope(ropes[i], ANCHORS[i], _b.copy(e).applyMatrix4(seat.matrixWorld)));
      sit.time = 1.1 + 1.0 * Math.sin(t * 0.5); // stay in the clip's seated 0-2.2 s; later parts lean forward off the seat
      swinger.mixer.update(0);

      // Swimmer
      const lt = ((t % CYCLE) + CYCLE) % CYCLE;
      const st = swimmerState(lt);
      swimmer.holder.position.copy(st.pos);
      swimmer.holder.rotation.y = st.yaw - swimmer.modelYaw;
      for (const [n, a] of Object.entries(A)) { a.setEffectiveWeight(st.w[n] ?? 0); a.time = st.tm[n] ?? 0; }
      swimmer.mixer.update(0);
      splash.update(lt - SPLASH_T);
      return lt;
    },
  };
}
