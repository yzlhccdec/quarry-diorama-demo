import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { createWater, patchCaustics, shared, DRY_LAYER, LIGHT_LAYER, WATER_Y } from './water.js';
import { createCharacters, CYCLE, SPLASH_T, WATER_FRAME } from './characters.js';
import { createEcosystem, patchWind } from './ecosystems.js';
import { Ambience } from './audio.js';
import './style.css';

const params = new URLSearchParams(location.search);
const capture = params.has('capture');
const MOBILE_UA = /Android|iPhone|iPad|iPod|Mobile|MicroMessenger|HarmonyOS/i;
const QUALITY = ['mobile', 'desktop'].includes(params.get('quality')) ? params.get('quality')
  : matchMedia('(pointer: coarse)').matches || MOBILE_UA.test(navigator.userAgent) || Math.min(innerWidth, innerHeight) <= 768 ? 'mobile' : 'desktop';
const MOBILE = QUALITY === 'mobile';
document.body.classList.toggle('capture', capture);
document.body.classList.toggle('q-mobile', MOBILE);

// Directory of this page whether it is served as /demo, /demo/ or /demo/index.html.
const BASE = new URL(location.pathname.replace(/\/[^/]*\.[a-z0-9]+$/i, '').replace(/\/?$/, '/'), location.origin);
const asset = (p) => new URL(p, BASE).href;

const $ = (id) => document.getElementById(id);
const state = { t: 2, paused: capture, ready: false, lost: false, failed: false, frames: 0, fps: 0 };
let resolveReady, rejectReady;
const ready = new Promise((res, rej) => { resolveReady = res; rejectReady = rej; });
ready.catch(() => {}); // failures are reported on the page by fail()

let renderer, scene, camera, controls, sun, water, characters, eco, quarry;
const ambience = new Ambience();

function stage(text, frac) {
  $('stage').textContent = text;
  if (frac !== undefined) $('progress').style.width = `${Math.min(frac, 1) * 100}%`;
}

function fail(err) {
  if (state.failed) return;
  state.failed = true;
  console.error(err);
  renderer?.setAnimationLoop(null);
  const msg = String(err?.message ?? err);
  const why = /WebGL|context/i.test(msg) ? '此浏览器或设备无法创建 WebGL2 画布，请开启硬件加速或换用最新版 Chrome / Safari。'
    : /fetch|network|Failed to load|404/i.test(msg) ? '模型下载失败，请检查网络后重试。' : msg;
  document.body.classList.remove('loaded');
  document.body.classList.add('failed');
  stage(`加载失败：${why}`);
  $('retry').hidden = false;
  rejectReady(err);
}
$('retry').addEventListener('click', () => location.reload());
addEventListener('error', (e) => state.ready || fail(e.error ?? e.message));
addEventListener('unhandledrejection', (e) => state.ready || fail(e.reason));

function makeEnvironment() {
  const pmrem = new THREE.PMREMGenerator(renderer), room = new RoomEnvironment();
  scene.environment?.dispose();
  scene.environment = pmrem.fromScene(room, 0.04).texture;
  room.dispose();
  pmrem.dispose();
}

const NAMES = ['quarry_block', 'tree_foliage', 'props', 'bicycle', 'swinger', 'swimmer'];
const loaded = {};

async function boot() {
  stage('初始化 WebGL2...', 0.02);
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance', preserveDrawingBuffer: capture });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(innerWidth, innerHeight);
  renderer.setClearColor(0x000000, 0);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap; // r187 removed PCFSoftShadowMap; PCF + shadow.radius gives the soft edge.
  const canvas = renderer.domElement;
  $('app').appendChild(canvas);
  canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); state.lost = true; });
  // three.js re-creates its GL objects lazily; render-target contents (env map, height/light caches, waves) must be redone.
  canvas.addEventListener('webglcontextrestored', () => {
    try {
      makeEnvironment();
      if (quarry) water.bake(quarry);
      state.lost = false;
    } catch (e) { fail(e); }
  });

  scene = new THREE.Scene();
  makeEnvironment();
  scene.environmentIntensity = 0.22;

  camera = new THREE.PerspectiveCamera(26, innerWidth / innerHeight, 0.5, 220);
  camera.layers.enable(DRY_LAYER);
  controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.minDistance = 8;
  controls.maxDistance = 90;
  controls.maxPolarAngle = THREE.MathUtils.degToRad(84);
  controls.autoRotateSpeed = 0.6;
  controls.addEventListener('start', () => { tween = null; preset = null; }); // a drag or pinch wins over any camera flight

  // Lights: warm low sun (the only directional light; caustics read it back), cool sky, soft cool rim from behind.
  // From upper-left-front so the canopy (x -6..4, z -8..1.8) shades the back walls, the water and the sun ledge.
  const SUN_DIR = new THREE.Vector3(-0.32, 0.86, 0.42).normalize(); // higher: lights the front/middle floor and left cliff, canopy still shades the back
  shared.uSunDir.value.copy(SUN_DIR);
  sun = new THREE.DirectionalLight(0xffcf8f, 5.2);
  sun.position.copy(SUN_DIR).multiplyScalar(40);
  sun.target.position.set(0, 3, 0);
  sun.castShadow = true;
  sun.shadow.mapSize.setScalar(MOBILE ? 2048 : 4096);
  Object.assign(sun.shadow.camera, { left: -10, right: 10, top: 10, bottom: -10, near: 15, far: 70 }).updateProjectionMatrix();
  sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.035;
  sun.shadow.radius = 4; // softer canopy edge so the pool isn't split into hard lit / dead halves
  sun.shadow.camera.layers.enableAll(); // own layer mask: dry meshes keep casting while the refraction pass hides them
  sun.layers.enable(LIGHT_LAYER);
  scene.add(sun, sun.target);
  scene.add(new THREE.HemisphereLight(0xcfe2ff, 0x6a5840, 0.5)); // low fill so the sun's dappled shadows read
  const rim = new THREE.PointLight(0x9cc2ff, 0.3, 0, 0); // unshadowed, keep weak
  rim.position.set(-18, 12, -14);
  scene.add(rim);

  water = createWater(renderer, scene, camera, { mobile: MOBILE, analytic: params.get('waterFallback') === '1' });

  // Download with real byte progress; the manifest gives exact sizes up front so the bar never jumps backwards.
  const dir = MOBILE ? 'assets-mobile' : 'assets';
  let sizes = {};
  try { sizes = (await (await fetch(asset('assets-mobile/manifest.json'))).json())[QUALITY].files; } catch { /* fall back to Content-Length */ }
  const got = {}, total = {};
  for (const n of NAMES) total[n] = sizes[`${dir}/${n}.glb`] || 0;
  const sum = (o) => Object.values(o).reduce((a, b) => a + b, 0);
  const MiB = (b) => (b / 1048576).toFixed(1);
  const onProgress = (n) => (e) => {
    got[n] = e.loaded;
    if (!total[n] && e.total) total[n] = e.total;
    const a = sum(got), b = sum(total);
    stage(b ? `下载模型 ${MiB(Math.min(a, b))} / ${MiB(b)} MB` : `下载模型 ${MiB(a)} MB`, 0.05 + 0.85 * (b ? Math.min(a / b, 1) : 0));
  };
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  const queue = [...NAMES];
  const worker = async () => {
    for (let n; (n = queue.shift()); ) loaded[n.split('_')[0]] = await loader.loadAsync(asset(`${dir}/${n}.glb`), onProgress(n));
  };
  await Promise.all(Array.from({ length: MOBILE ? 2 : NAMES.length }, worker)); // mobile: 2 at a time keeps the decode memory peak low
  const aniso = Math.min(MOBILE ? 4 : 8, renderer.capabilities.getMaxAnisotropy());
  for (const g of Object.values(loaded)) g.scene.traverse((o) => {
    for (const m of [o.material ?? []].flat()) for (const v of Object.values(m)) if (v?.isTexture) v.anisotropy = aniso;
  });

  stage('准备水面与光影...', 0.93);
  await new Promise((r) => requestAnimationFrame(() => setTimeout(r))); // let the text paint before the synchronous setup

  quarry = loaded.quarry.scene;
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
  eco = createEcosystem(scene, { analytic: water.info.mode === 'analytic', fishShadows: !MOBILE });

  update(state.t);
  scene.updateMatrixWorld(true);
  // Hero frame: the quarry block's corners plus every 8th tree vertex. The tree's own box overhangs the block at the
  // back, and its far top corner would reserve empty sky above the canopy.
  const box = new THREE.Box3().setFromObject(quarry);
  PRESETS.hero.points = Array.from({ length: 8 }, (_, i) => new THREE.Vector3(
    (i & 1 ? box.max : box.min).x, (i & 2 ? box.max : box.min).y, (i & 4 ? box.max : box.min).z));
  tree.traverse((o) => {
    const p = o.isMesh && o.geometry.attributes.position;
    for (let i = 0; p && i < p.count; i += 8) PRESETS.hero.points.push(new THREE.Vector3().fromBufferAttribute(p, i).applyMatrix4(o.matrixWorld));
  });

  // Mobile: static meshes wholly above the water never show through it, so the refraction copy skips them.
  // The swimmer, fish and floating leaves move in and out of the water and stay on layer 0.
  if (MOBILE) {
    const b = new THREE.Box3();
    for (const root of [quarry, tree, props, loaded.bicycle.scene, loaded.swinger.scene]) root.traverse((o) => {
      if (o.isMesh && b.setFromObject(o).min.y > WATER_Y + 0.3) o.layers.set(DRY_LAYER);
    });
  }
  renderer.compile(scene, camera);
  stage('就绪', 1);
  state.ready = true;
  document.body.classList.add('loaded'); // before the first fit: the HUD has to be laid out to be kept clear
  goPreset('hero', false);
  renderer.setAnimationLoop(loop);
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

// Camera presets are fitted on both axes: every point must land inside the frustum (minus a margin and the HUD strip).
const PRESETS = {
  hero: { az: 45, el: 26.7, target: [0, 4.3, 0], min: 30.9, points: [] }, // points: diorama bounding-box corners, set after load
  // The dive ledge, the entry and the swim loop, plus both ends of the glass section so its sides are never cut.
  water: { az: 38, el: 16, target: [2.0, 2.0, 3.2], min: 17,
    points: [...WATER_FRAME, ...[[-2.9, 5], [5, 5], [5, 2.8]].map(([x, z]) => new THREE.Vector3(x, WATER_Y, z)), new THREE.Vector3(5, 0, 5)] },
};
const _f = new THREE.Vector3(), _r = new THREE.Vector3(), _u = new THREE.Vector3(), _p = new THREE.Vector3();
let low = 0, tv = 0; // set by fitDistance: NDC height the HUD covers at the bottom, tan of half the vertical fov
function fitDistance(dir, target, points) {
  _f.copy(dir).negate();
  _r.crossVectors(_f, camera.up).normalize();
  _u.crossVectors(_r, _f);
  const m = MOBILE ? 0.08 : 0.04;
  const hud = $('hud').getBoundingClientRect();
  low = hud.height ? ((innerHeight - hud.top) / innerHeight) * 2 : 0;
  tv = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  const th = tv * camera.aspect;
  let d = 0;
  for (const q of points) {
    _p.subVectors(q, target);
    const x = _p.dot(_r), y = _p.dot(_u), z = _p.dot(_f); // z: depth beyond the target
    // Point at depth d + z stays inside when |x| <= (d + z) * th, and y between the HUD top and the frame top.
    d = Math.max(d, Math.abs(x) / (th * (1 - m)) - z, y > 0 ? y / (tv * (1 - m)) - z : -y / (tv * Math.max(0.2, 1 - m - low)) - z);
  }
  return d;
}
function pose(P, dist = 0) {
  const t = new THREE.Vector3(...P.target), a = THREE.MathUtils.degToRad(P.az), e = THREE.MathUtils.degToRad(P.el);
  const dir = new THREE.Vector3(Math.cos(e) * Math.sin(a), Math.sin(e), Math.cos(e) * Math.cos(a));
  let d = dist;
  if (!(d > 0)) {
    d = Math.max(P.min, fitDistance(dir, t, P.points));
    // Centre what is on screen (the whole diorama, not only the must-keep points) in the free band (frame top to HUD top),
    // slightly above its middle, as far as the must-keep points stay inside the band; then refit around the new target.
    // A close-up that overflows the band thus rests on its lowest kept point instead of leaving the bottom empty.
    // Measured with the real projection (the depth-relative estimate is off at close range), so pan and refit a few times.
    const p0 = camera.position.clone(), q0 = camera.quaternion.clone();
    const ext = (pts) => pts.reduce(([lo, hi], q) => { const y = _p.copy(q).project(camera).y; return [Math.min(lo, y), Math.max(hi, y)]; }, [Infinity, -Infinity]);
    const m = MOBILE ? 0.08 : 0.04; // same margin as fitDistance
    for (let i = 0; i < 3; i++) {
      camera.position.copy(dir).multiplyScalar(d).add(t);
      camera.lookAt(t);
      camera.updateMatrixWorld();
      const [lo, hi] = ext(P.points), [slo, shi] = ext(PRESETS.hero.points);
      const c = (Math.min(lo, slo) + Math.max(hi, shi)) / 2;
      const shift = Math.min(Math.max(low / 2 + 0.04 - c, -1 + m + low - lo), 1 - m - hi); // NDC, points kept in the band
      t.addScaledVector(_u, -shift * d * tv);
      d = Math.max(P.min, fitDistance(dir, t, P.points));
    }
    camera.position.copy(p0); camera.quaternion.copy(q0); camera.updateMatrixWorld();
  }
  controls.maxDistance = Math.max(90, d * 1.3); // tall portrait fits can sit beyond the default zoom-out limit
  return { p: dir.multiplyScalar(d).add(t), t };
}

let tween = null, preset = 'hero';
function goPreset(name, fly = true) {
  preset = name;
  const to = pose(PRESETS[name]);
  if (fly) {
    tween = { from: { p: camera.position.clone(), t: controls.target.clone() }, to, k: 0 };
  } else {
    tween = null;
    camera.position.copy(to.p);
    controls.target.copy(to.t);
    controls.update();
  }
}

function render() {
  water.render();
  state.frames++;
}

const timer = new THREE.Timer();
let fpsAcc = 0, fpsN = 0;
function loop(time) {
  timer.update(time);
  const dt = Math.min(timer.getDelta(), 0.1);
  if (!state.ready || state.lost) return;
  try {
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
    controls.update(dt);
    render();
  } catch (e) { fail(e); }
}

let portrait = innerHeight > innerWidth;
function resize() {
  if (!water) return;
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
  const s = renderer.getDrawingBufferSize(new THREE.Vector2());
  water.setSize(s.x, s.y);
  const p = innerHeight > innerWidth;
  // Re-fit after a rotation, or while still on an untouched preset; never fight a user who has moved the camera.
  if (state.ready && (p !== portrait || (preset && !controls.autoRotate))) goPreset(preset ?? 'hero', false);
  portrait = p;
}
addEventListener('resize', resize);

document.addEventListener('visibilitychange', () => {
  ambience.setHidden(document.hidden);
  if (renderer && state.ready && !state.failed) renderer.setAnimationLoop(document.hidden ? null : loop);
});

// HUD
const hud = $('hud');
const btn = (act) => hud.querySelector(`[data-act="${act}"]`);
const press = (b, on) => { b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on)); };
const qb = btn('quality');
qb.textContent = MOBILE ? '移动档' : '高画质';
qb.title = `当前${qb.textContent}，点击切换到${MOBILE ? '高画质' : '移动档'}`;
qb.setAttribute('aria-label', qb.title);
ambience.onchange = (on) => press(btn('audio'), on);
hud.addEventListener('click', async (e) => {
  const b = e.target.closest('button');
  if (!b || !state.ready) return;
  const act = b.dataset.act;
  if (act === 'hero' || act === 'water') { controls.autoRotate = false; press(btn('orbit'), false); goPreset(act); }
  if (act === 'orbit') press(b, (controls.autoRotate = !controls.autoRotate));
  if (act === 'audio') press(b, await ambience.toggle());
  if (act === 'quality') {
    const u = new URL(location.href);
    u.searchParams.set('quality', MOBILE ? 'desktop' : 'mobile');
    location.href = u.href;
  }
});

window.__DIORAMA__ = {
  ready,
  quality: QUALITY,
  setCamera(az, el, dist, target) {
    tween = null; preset = null;
    const to = pose({ ...PRESETS.hero, az, el, target: target ?? PRESETS.hero.target }, dist);
    camera.position.copy(to.p); controls.target.copy(to.t); controls.update(); render();
  },
  preset(name) { goPreset(name, false); render(); },
  setTime(sec) { state.paused = true; state.t = sec; update(sec); controls.update(); render(); },
  play() { state.paused = false; },
  getStats() {
    const i = renderer.info, w = water.info;
    const gl = renderer.getContext();
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    return {
      t: state.t, cycle: CYCLE, fps: state.fps, frames: state.frames,
      calls: i.render.calls, triangles: i.render.triangles, // summed over every pass of the last frame (caustics, refraction, shadow, main)
      passes: w.passes, camDist: +camera.position.distanceTo(controls.target).toFixed(2),
      textures: i.memory.textures, geometries: i.memory.geometries,
      quality: QUALITY, waterMode: w.mode, dpr: renderer.getPixelRatio(), simSize: w.simSize, causticsSize: w.causticsSize,
      refractionScale: w.refractionScale, shadowSize: sun.shadow.mapSize.x, water: w,
      gpu: dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
    };
  },
  swimmerState: (t) => characters.swimmerState(((t % CYCLE) + CYCLE) % CYCLE),
};

boot().catch(fail);
