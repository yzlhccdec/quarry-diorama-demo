import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { WATER_Y, shared, patchCaustics, ANALYTIC_GLSL } from './water.js';

// Gentle wind sway on foliage; the same patch goes on the shadow depth material so the dappled shadows move too.
export function patchWind(material, amp) {
  const prev = material.onBeforeCompile;
  material.onBeforeCompile = (shader, r) => {
    prev?.call(material, shader, r);
    shader.uniforms.uTime = shared.uTime;
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nuniform float uTime;')
      .replace('#include <begin_vertex>', `#include <begin_vertex>
        {
          vec3 w0 = (modelMatrix * vec4(transformed, 1.0)).xyz;
          float gust = 0.65 + 0.35 * sin(uTime * 0.37 + w0.x * 0.15);
          transformed.x += (sin(uTime * 1.6 + w0.x * 0.8 + w0.z * 0.6) * 0.6 + sin(uTime * 2.9 + w0.y * 1.7) * 0.4) * ${amp.toFixed(4)} * gust;
          transformed.z += cos(uTime * 1.3 + w0.x * 0.7 + w0.y * 0.9) * ${(amp * 0.6).toFixed(4)} * gust;
          transformed.y += sin(uTime * 3.3 + w0.z * 2.1 + w0.x) * ${(amp * 0.3).toFixed(4)};
        }`);
  };
  material.customProgramCacheKey = () => `wind${amp}` + (prev ? 'c' : '');
}

function rng(seed) {
  return () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
}

function fishGeometry() {
  const body = new THREE.SphereGeometry(1, 14, 10);
  body.scale(0.095, 0.034, 0.024);
  const tail = new THREE.BufferGeometry();
  tail.setAttribute('position', new THREE.Float32BufferAttribute([-0.085, 0, 0, -0.15, 0.04, 0, -0.15, -0.04, 0], 3));
  tail.setAttribute('normal', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
  tail.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 1, 1], 2));
  tail.setIndex([0, 1, 2]);
  return mergeGeometries([body.toNonIndexed(), tail.toNonIndexed()]);
}

function leafGeometry() {
  const s = new THREE.Shape();
  s.moveTo(0, -0.07);
  s.quadraticCurveTo(0.045, -0.02, 0, 0.075);
  s.quadraticCurveTo(-0.045, -0.02, 0, -0.07);
  const g = new THREE.ShapeGeometry(s, 6);
  g.rotateX(-Math.PI / 2);
  return g;
}

function dragonfly() {
  const g = new THREE.Group();
  const bodyMat = new THREE.MeshStandardMaterial({ color: 0x1f8fa8, metalness: 0.6, roughness: 0.3 });
  const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.011, 0.17, 4, 8), bodyMat);
  body.rotation.z = Math.PI / 2;
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.02, 10, 8), new THREE.MeshStandardMaterial({ color: 0x2c5a3a, roughness: 0.25, metalness: 0.4 }));
  head.position.x = 0.1;
  g.add(body, head);
  const wingMat = new THREE.MeshPhysicalMaterial({ color: 0xdff6ff, transparent: true, opacity: 0.38, roughness: 0.15, iridescence: 1, iridescenceIOR: 1.4, side: THREE.DoubleSide, depthWrite: false });
  const wingGeo = new THREE.PlaneGeometry(0.028, 0.12).translate(0, 0.06, 0).rotateX(-Math.PI / 2);
  const wings = [];
  for (const [x, side] of [[0.04, 1], [0.04, -1], [0.005, 1], [0.005, -1]]) {
    const w = new THREE.Mesh(wingGeo, wingMat);
    w.position.set(x, 0.008, 0);
    w.userData.side = side;
    if (side < 0) w.rotation.y = Math.PI;
    g.add(w);
    wings.push(w);
  }
  g.userData.wings = wings;
  return g;
}

// analytic: no simulated height field (fallback water), so leaves bob on the analytic ripples instead.
export function createEcosystem(scene, { analytic = false, fishShadows = true } = {}) {
  const group = new THREE.Group();
  group.name = 'Ecosystem';
  scene.add(group);

  // 10 fish: orange-red and gold-white, tails wiggle in the vertex shader by instance id.
  const fishMat = new THREE.MeshStandardMaterial({ roughness: 0.35, metalness: 0.05, side: THREE.DoubleSide });
  fishMat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = shared.uTime;
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nuniform float uTime;')
      .replace('#include <begin_vertex>', `#include <begin_vertex>
        float tailW = 1.0 - smoothstep(-0.15, 0.02, transformed.x);
        transformed.z += sin(uTime * 11.0 + float(gl_InstanceID) * 1.7 + transformed.x * 30.0) * 0.035 * tailW;`);
    // A little self-glow in their own colour so they still read as orange/gold through the deep jade water.
    shader.fragmentShader = shader.fragmentShader.replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\n totalEmissiveRadiance += vColor.rgb * 0.3;');
  };
  patchCaustics(fishMat);
  const fish = new THREE.InstancedMesh(fishGeometry(), fishMat, 10);
  fish.castShadow = fishShadows;
  const fishColors = ['#ff5a1a', '#ff8a2c', '#ffe2a8', '#ff4a18', '#ffc84a', '#ff6e22', '#fff0d0', '#f04a14', '#ffa834', '#ff5e1f'];
  const r = rng(11);
  const fishP = fishColors.map((c, i) => {
    fish.setColorAt(i, new THREE.Color(c));
    return { cx: -0.3 + (r() - 0.5) * 1.0, cz: 1.0 + (r() - 0.5) * 2.0, rx: 0.7 + r() * 0.8, rz: 1.0 + r() * 1.4, y: 1.75 + r() * 1.0, w: 0.18 + r() * 0.14, ph: r() * 6.28, dir: r() < 0.5 ? -1 : 1 };
  });
  group.add(fish);

  // 18 fallen leaves drifting on the surface.
  const leafMat = new THREE.MeshStandardMaterial({ roughness: 0.7, side: THREE.DoubleSide });
  // Bob and tilt on the simulated surface: h and its gradient (sim .r, .ba) sampled at the leaf centre.
  leafMat.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, { uSim: shared.uSim, uDomain: shared.uDomain, uTime: shared.uTime });
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>
        uniform sampler2D uSim; uniform vec3 uDomain; uniform float uTime;
        ${ANALYTIC_GLSL}
        vec4 leafSim() {
          ${analytic ? 'return waveAt((modelMatrix * instanceMatrix[3]).xz, uTime);'
            : 'return texture2D(uSim, ((modelMatrix * instanceMatrix[3]).xz - uDomain.xy) / uDomain.z);'}
        }`)
      .replace('#include <beginnormal_vertex>', `#include <beginnormal_vertex>
        vec4 lsim = leafSim();
        objectNormal = transpose(mat3(instanceMatrix)) * normalize(vec3(-lsim.b, 1.0, -lsim.a));`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>
        transformed.y += lsim.r + dot((mat3(instanceMatrix) * transformed).xz, lsim.ba);`);
    shader.fragmentShader = shader.fragmentShader.replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\n totalEmissiveRadiance += vColor.rgb * 0.18;');
  };
  const leaves = new THREE.InstancedMesh(leafGeometry(), leafMat, 18);
  leaves.receiveShadow = true;
  const leafColors = ['#f2c230', '#e3922a', '#b4cf3e', '#f0b23a', '#d4622c', '#f6da4c', '#9cc63a'];
  const leafP = Array.from({ length: 18 }, (_, i) => {
    leaves.setColorAt(i, new THREE.Color(leafColors[i % leafColors.length]));
    const inRight = i >= 15;
    return { x: inRight ? 3.0 + r() * 1.6 : -2.4 + r() * 4.0, z: inRight ? 2.2 + r() * 2.5 : -1.6 + r() * 5.6, a: r() * 6.28, sp: 0.05 + r() * 0.06, rad: 0.15 + r() * 0.35, ph: r() * 6.28 };
  });
  group.add(leaves);

  // 3 dragonflies.
  const flies = [[-1.6, 5.0, 2.2], [1.2, 5.7, 3.4], [-2.6, 6.3, 0.6]].map((c, i) => {
    const d = dragonfly();
    d.userData.c = new THREE.Vector3(...c);
    d.userData.ph = i * 2.1;
    group.add(d);
    return d;
  });

  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler(), p = new THREE.Vector3(), one = new THREE.Vector3(1, 1, 1);
  const flyPos = (c, ph, t, out) => out.set(
    c.x + Math.sin(t * 0.43 + ph) * 1.1 + Math.sin(t * 1.7 + ph * 2) * 0.18,
    c.y + Math.sin(t * 0.9 + ph) * 0.35,
    c.z + Math.sin(t * 0.31 + ph * 1.3) * 1.2 + Math.cos(t * 2.1 + ph) * 0.12);
  const prev = new THREE.Vector3();

  return {
    group,
    update(t) {
      fishP.forEach((f, i) => {
        const a = t * f.w * f.dir + f.ph;
        p.set(f.cx + Math.sin(a) * f.rx, f.y + Math.sin(t * 0.5 + f.ph) * 0.25, f.cz + Math.sin(a * 2.0) * f.rz * 0.5);
        const dx = Math.cos(a) * f.rx * f.dir, dz = Math.cos(a * 2.0) * f.rz * f.dir;
        e.set(0, Math.atan2(-dz, dx), 0);
        fish.setMatrixAt(i, m.compose(p, q.setFromEuler(e), one));
      });
      fish.instanceMatrix.needsUpdate = true;

      leafP.forEach((l, i) => {
        const x = l.x + Math.sin(t * l.sp + l.ph) * l.rad, z = l.z + Math.cos(t * l.sp * 0.8 + l.ph) * l.rad;
        p.set(x, WATER_Y + 0.006, z); // height and tilt come from the sim in the vertex shader
        e.set(0, l.a + t * 0.05, 0);
        leaves.setMatrixAt(i, m.compose(p, q.setFromEuler(e), one));
      });
      leaves.instanceMatrix.needsUpdate = true;

      for (const d of flies) {
        const { c, ph } = d.userData;
        flyPos(c, ph, t, d.position);
        flyPos(c, ph, t - 0.05, prev);
        d.rotation.set(0, Math.atan2(-(d.position.z - prev.z), d.position.x - prev.x), 0);
        for (const w of d.userData.wings) w.rotation.x = Math.sin(t * 70 + ph + (w.position.x > 0.02 ? 0 : 1.2)) * 0.5 * w.userData.side;
      }
    },
  };
}
