import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { createWater, patchCaustics, shared } from './water.js';
import { createCharacters, CYCLE, SPLASH_T } from './characters.js';
import { createEcosystem, patchWind } from './ecosystems.js';
import { Ambience } from './audio.js';
import './style.css';

const capture = new URLSearchParams(location.search).has('capture');
document.body.classList.toggle('capture', capture);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance', preserveDrawingBuffer: capture });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.setClearColor(0x000000, 0);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap; // r187 removed PCFSoftShadowMap; PCF + shadow.radius gives the soft edge.
document.getElementById('app').appendChild(renderer.domElement);

const scene = new THREE.Scene();
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.22;

const camera = new THREE.PerspectiveCamera(26, innerWidth / innerHeight, 0.5, 220);
const TARGET = new THREE.Vector3(0, 4.3, 0);
camera.position.set(19.5, 18.2, 19.5);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.copy(TARGET);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.minDistance = 8;
controls.maxDistance = 90;
controls.maxPolarAngle = THREE.MathUtils.degToRad(84);
controls.autoRotateSpeed = 0.6;

// Lights: warm low sun (the only directional light; caustics read it back), cool sky, soft cool rim from behind.
// From upper-left-front so the canopy (x -6..4, z -8..1.8) shades the back walls, the water and the sun ledge.
const SUN_DIR = new THREE.Vector3(-0.32, 0.86, 0.42).normalize(); // higher: lights the front/middle floor and left cliff, canopy still shades the back
shared.uSunDir.value.copy(SUN_DIR);
const sun = new THREE.DirectionalLight(0xffcf8f, 5.2);
sun.position.copy(SUN_DIR).multiplyScalar(40);
sun.target.position.set(0, 3, 0);
sun.castShadow = true;
sun.shadow.mapSize.set(4096, 4096);
Object.assign(sun.shadow.camera, { left: -10, right: 10, top: 10, bottom: -10, near: 15, far: 70 }).updateProjectionMatrix();
sun.shadow.bias = -0.0004;
sun.shadow.normalBias = 0.035;
sun.shadow.radius = 4; // softer canopy edge so the pool isn't split into hard lit / dead halves
scene.add(sun, sun.target);
scene.add(new THREE.HemisphereLight(0xcfe2ff, 0x6a5840, 0.5)); // low fill so the sun's dappled shadows read
const rim = new THREE.PointLight(0x9cc2ff, 0.3, 0, 0); // unshadowed, keep weak
rim.position.set(-18, 12, -14);
scene.add(rim);

const water = createWater(renderer, scene, camera);
const ambience = new Ambience();

const state = { t: 2, paused: capture, ready: false, frames: 0, fps: 0 };
let characters, eco;

const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
const progress = document.getElementById('progress');
const names = ['quarry_block', 'tree_foliage', 'props', 'bicycle', 'swinger', 'swimmer'];
const loaded = {};

let resolveReady;
const ready = new Promise((r) => (resolveReady = r));

async function init() {
  let done = 0;
  await Promise.all(names.map(async (n) => {
    loaded[n.split('_')[0]] = await loader.loadAsync(`./assets/${n}.glb`);
    progress.style.width = `${(++done / names.length) * 100}%`;
  }));

  const quarry = loaded.quarry.scene;
  quarry.traverse((o) => {
    if (!o.isMesh) return;
    o.castShadow = o.receiveShadow = true;
    for (const m of [o.material].flat()) {
      m.metalness = 0;
      patchCaustics(m, { wet: true });
    }
  });
  scene.add(quarry);
  water.bake(quarry);

  const tree = loaded.tree.scene;
  tree.traverse((o) => {
    if (!o.isMesh) return;
    o.castShadow = o.receiveShadow = true;
    const m = (o.material = o.material.clone()); // shrubs and canopy share one material; each needs its own wind patch
    if (m.alphaTest > 0 || m.transparent) {
      m.alphaTest = 0.42;
      m.transparent = false;
      m.side = m.shadowSide = THREE.DoubleSide;
      const amp = o.name.includes('Ivy') ? 0.018 : o.name.includes('Shrub') ? 0.014 : 0.03;
      // Ivy hangs on the shadowed cut faces and read as black dots; lift it with a faint warm-green glow.
      if (o.name.includes('Ivy')) { m.color.multiplyScalar(1.35); m.emissive.set(0x162e12); m.emissiveIntensity = 0.45; m.roughness = 0.9; }
      patchWind(m, amp);
      o.customDepthMaterial = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, map: m.map, alphaTest: 0.42, side: THREE.DoubleSide });
      patchWind(o.customDepthMaterial, amp);
    } else {
      m.metalness = 0;
    }
  });
  scene.add(tree);

  const props = loaded.props.scene;
  props.traverse((o) => {
    if (!o.isMesh) return;
    o.castShadow = o.receiveShadow = true;
    if (o.material.transparent) { o.material.transparent = false; o.material.alphaTest = 0.35; }
  });
  scene.add(props);

  characters = createCharacters(scene, { bicycle: loaded.bicycle, swinger: loaded.swinger, swimmer: loaded.swimmer }, props);
  eco = createEcosystem(scene);

  update(state.t);
  renderer.compile(scene, camera);
  state.ready = true;
  document.body.classList.add('loaded');
  resolveReady(true);
}

let lastLt = 0;
function update(t) {
  shared.uTime.value = t;
  water.update(t, characters.waterImpulses); // called per sim sub-step with that step's time
  const lt = characters.update(t);
  if (!state.paused && lastLt < SPLASH_T && lt >= SPLASH_T) ambience.splash();
  lastLt = lt;
  eco.update(t);
}

function fitDistance(base) {
  const need = 8.4 / (Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.aspect);
  return Math.max(base, need);
}

function setCamera(azDeg, elDeg, dist, target) {
  const tgt = target ? new THREE.Vector3(...target) : TARGET.clone();
  const az = THREE.MathUtils.degToRad(azDeg), el = THREE.MathUtils.degToRad(elDeg);
  const d = dist > 0 ? dist : fitDistance(30.9);
  camera.position.set(tgt.x + d * Math.cos(el) * Math.sin(az), tgt.y + d * Math.sin(el), tgt.z + d * Math.cos(el) * Math.cos(az));
  controls.target.copy(tgt);
  controls.update();
}

// Smooth camera move for the HUD presets.
let tween = null;
function flyTo(az, el, dist, target) {
  const from = { p: camera.position.clone(), t: controls.target.clone() };
  setCamera(az, el, dist, target);
  const to = { p: camera.position.clone(), t: controls.target.clone() };
  camera.position.copy(from.p);
  controls.target.copy(from.t);
  tween = { from, to, k: 0 };
}

function render() {
  water.render();
  state.frames++;
}

const clock = new THREE.Clock();
let fpsAcc = 0, fpsN = 0;
renderer.setAnimationLoop(() => {
  const dt = Math.min(clock.getDelta(), 0.1);
  if (!state.ready) return;
  fpsAcc += dt; fpsN++;
  if (fpsAcc > 0.5) { state.fps = fpsN / fpsAcc; fpsAcc = fpsN = 0; }
  if (!state.paused) { state.t += dt; update(state.t); }
  if (tween) {
    tween.k = Math.min(1, tween.k + dt / 1.4);
    const e = 1 - Math.pow(1 - tween.k, 3);
    camera.position.lerpVectors(tween.from.p, tween.to.p, e);
    controls.target.lerpVectors(tween.from.t, tween.to.t, e);
    if (tween.k >= 1) tween = null;
  }
  controls.update();
  render();
});

function resize() {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
  const s = renderer.getDrawingBufferSize(new THREE.Vector2());
  water.setSize(s.x, s.y);
}
addEventListener('resize', resize);
setCamera(45, 26.7, fitDistance(30.9));

// HUD
const HERO = [45, 26.7, 0];
const CLOSE = [38, 16, 17, [2.0, 2.0, 3.2]];
document.getElementById('hud').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  const act = b.dataset.act;
  if (act === 'hero') flyTo(...HERO);
  if (act === 'water') flyTo(...CLOSE);
  if (act === 'orbit') b.classList.toggle('on', (controls.autoRotate = !controls.autoRotate));
  if (act === 'audio') b.classList.toggle('on', ambience.toggle());
});

window.__DIORAMA__ = {
  ready,
  setCamera(az, el, dist, target) { tween = null; setCamera(az, el, dist, target); render(); },
  setTime(sec) { state.paused = true; state.t = sec; update(sec); controls.update(); render(); },
  play() { state.paused = false; },  getStats() {
    const i = renderer.info;
    const gl = renderer.getContext();
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    return { t: state.t, cycle: CYCLE, fps: state.fps, frames: state.frames, calls: i.render.calls, triangles: i.render.triangles, textures: i.memory.textures, geometries: i.memory.geometries, water: water.info, gpu: dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER) };
  },
  swimmerState: (t) => characters.swimmerState(((t % CYCLE) + CYCLE) % CYCLE),
};

init().catch((err) => {
  console.error(err);
  document.getElementById('loading').textContent = `加载失败：${err.message}`;
});
