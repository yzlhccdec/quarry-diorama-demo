import * as THREE from 'three';
import { GPUComputationRenderer } from 'three/addons/misc/GPUComputationRenderer.js';

// Physical pool water:
//   Pass 0 (once): top-down height map -> wetMask, and a sun-space cache of the submerged quarry (lightEnv).
//   Pass 1: 2D wave equation on a GPGPU ping-pong grid with reflecting rock and absorbing glass faces.
//   Pass 2: refracted-ray caustics into sun space (area ratio of a grid; desktop one draw per RGB wavelength, mobile one merged draw).
//   Pass 3/4: refractive surface (sceneRT + Beer-Lambert) with RNM micro normals, and the two glass section walls.
// Without float colour targets (or ?waterFallback=1) passes 0-2 are replaced by analytic ripples (WATER_ANALYTIC).

export const WATER_Y = 3.25;
export const DRY_LAYER = 1; // meshes wholly above the water: left out of the refraction copy, kept in shadows and the main pass
export const LIGHT_LAYER = 31; // shadow-casting lights also live here, so the shadow map can be drawn in a pass of its own
const DOM = { x0: -3.1, z0: -3.1, size: 8.1 }; // simulation domain: whole pool up to the glass at x = z = 5
const LDOM = { x0: -4.5, z0: -3.1, size: 9.8 }; // sun space, indexed where a sun ray crosses the water plane
const GLASS = 4.99;
const SIM_DT = 1 / 60;
const WAVE_C = 0.9; // m/s; CFL c*dt/dx = 0.47 <= 1/sqrt(2)
const MAX_STEPS = 12;
const IORS = [1.329, 1.333, 1.338];
// sim/grid/caust/env/micro: texel or vertex counts per side; surf: visible surface vertices per side (~one sim texel on desktop).
const TIERS = {
  desktop: { sim: 256, warm: 132, grid: 512, caust: 1024, env: 1024, micro: 512, modes: 64, surf: 256, refr: 1, samples: 4, iors: IORS },
  mobile: { sim: 128, warm: 64, grid: 128, caust: 512, env: 512, micro: 256, modes: 32, surf: 96, refr: 0.75, samples: 0, iors: [1.333] },
};

console.assert(WAVE_C * SIM_DT / (DOM.size / TIERS.desktop.sim) <= Math.SQRT1_2, 'wave sim violates CFL');

// Shared by the water meshes and every caustics-receiving material.
export const shared = {
  uTime: { value: 0 },
  uWaterY: { value: WATER_Y },
  uSunDir: { value: new THREE.Vector3(0.3, 0.8, 0.5).normalize() },
  uCaustic: { value: 1.6 },
  uCaustTex: { value: null },
  uLightEnv: { value: null },
  uLX: { value: new THREE.Vector4(LDOM.x0, LDOM.z0, 1 / LDOM.size, 0) },
  uShear: { value: new THREE.Vector2() },
  uSim: { value: null },
  uDomain: { value: new THREE.Vector3(DOM.x0, DOM.z0, DOM.size) },
};

// Analytic ripples in the sim layout (r = height, ba = gradient): the fallback surface and the leaves bob on it.
export const ANALYTIC_GLSL = /* glsl */ `
vec4 waveAt(vec2 p, float t) {
  const vec3 W[5] = vec3[5](vec3(5.1, 3.2, 0.0045), vec3(-3.4, 6.3, 0.0032), vec3(8.7, -2.9, 0.0022), vec3(2.2, 11.6, 0.0014), vec3(-12.8, -6.1, 0.0009));
  vec4 s = vec4(0.0);
  for (int i = 0; i < 5; i++) {
    float ph = dot(W[i].xy, p) - sqrt(9.81 * length(W[i].xy)) * 0.6 * t + float(i) * 1.7;
    s.r += W[i].z * sin(ph);
    s.ba += W[i].z * W[i].xy * cos(ph);
  }
  return s;
}
`;

const LIGHT_GLSL = /* glsl */ `
uniform float uWaterY;
uniform vec4 uLX;
uniform vec2 uShear;
// Sun space: where the sun ray through p crosses the water plane, normalised to the light domain.
vec2 lightUV(vec3 p) { return (p.xz + uShear * (uWaterY - p.y) - uLX.xy) * uLX.z; }
`;

// Receivers: wet waterline band (quarry only), caustics replacing the direct sun under water, slight depth tint.
export function patchCaustics(material, { wet = false, k = 1 } = {}) {
  if (material.userData.caustics) return; // several meshes can share one material
  material.userData.caustics = true;
  const prev = material.onBeforeCompile;
  material.onBeforeCompile = (shader, renderer) => {
    prev?.call(material, shader, renderer);
    Object.assign(shader.uniforms, shared);
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vCWorldPos;')
      .replace('#include <project_vertex>', `
        #ifdef USE_INSTANCING
          vCWorldPos = (modelMatrix * instanceMatrix * vec4(transformed, 1.0)).xyz;
        #else
          vCWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
        #endif
        #include <project_vertex>`);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
        varying vec3 vCWorldPos;
        uniform vec3 uSunDir; uniform float uCaustic;
        uniform sampler2D uCaustTex; uniform sampler2D uLightEnv;
        ${LIGHT_GLSL}
        float inPool(vec3 p) { return step(-3.1, p.x) * step(p.x, 4.985) * step(-3.1, p.z) * step(p.z, 4.985); }`)
      .replace('#include <color_fragment>', `#include <color_fragment>
        ${wet ? `float wetH = vCWorldPos.y - uWaterY;
        float wetN = 0.05 * sin(vCWorldPos.x * 7.0 + vCWorldPos.z * 5.0) + 0.04 * sin(vCWorldPos.z * 13.0 - vCWorldPos.x * 3.0);
        float wet = (1.0 - smoothstep(0.02, 0.17 + wetN, wetH)) * smoothstep(-0.10, -0.03, wetH) * inPool(vCWorldPos);
        diffuseColor.rgb *= mix(1.0, 0.6, wet);` : ''}`)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        ${wet ? 'roughnessFactor = mix(roughnessFactor, 0.18, wet);' : ''}`)
      .replace('#include <lights_fragment_end>', `#include <lights_fragment_end>
        #if NUM_DIR_LIGHTS > 0
        {
          vec3 P = vCWorldPos;
          vec2 luv = lightUV(P);
          vec3 caus = texture2D(uCaustTex, luv).rgb; // outside the branch: mip selection needs uniform control flow
          ${wet ? 'vec4 env = texture2D(uLightEnv, luv);' : ''}
          float uw = (1.0 - smoothstep(uWaterY - 0.05, uWaterY + 0.03, P.y)) * inPool(P)
                   * step(0.0, luv.x) * step(luv.x, 1.0) * step(0.0, luv.y) * step(luv.y, 1.0);
          if (uw > 0.0) {
            ${wet ? `// Depth residual: only the first submerged surface along the sun ray receives the focused light.
            caus *= 1.0 - env.a * smoothstep(0.10, 0.30, env.y - P.y);` : ''}
            vec3 atten = exp(-vec3(0.30, 0.055, 0.075) * max(uWaterY - P.y, 0.0) * 1.09); // sun path under water
            vec3 kc = mix(vec3(1.0), caus * uCaustic, ${k.toFixed(2)}) * atten;
            reflectedLight.directDiffuse *= mix(vec3(1.0), kc, uw);
            reflectedLight.directSpecular *= mix(vec3(1.0), kc, uw);
            reflectedLight.indirectDiffuse *= mix(vec3(1.0), vec3(0.55, 0.86, 0.80), uw);
          }
        }
        #endif`);
  };
  material.customProgramCacheKey = () => `caustics${k}` + (wet ? '-wet' : '') + (prev ? '-chained' : '');
  material.needsUpdate = true;
}

// ---------- Pass 0 ----------
const HEIGHT_VS = /* glsl */ `
uniform vec3 uDomain;
varying float vY;
void main() {
  vec4 w = modelMatrix * vec4(position, 1.0);
  vY = w.y;
  gl_Position = vec4((w.xz - uDomain.xy) / uDomain.z * 2.0 - 1.0, 1.0 - 2.0 * clamp((w.y + 1.0) / 12.0, 0.0, 1.0), 1.0);
}`;
const HEIGHT_FS = /* glsl */ `
varying float vY;
void main() {
  #ifdef WATER_ANALYTIC
  gl_FragColor = vec4((vY + 1.0) / 12.0, 0.0, 0.0, 1.0); // 8-bit target: y in [-1, 11] m
  #else
  gl_FragColor = vec4(vY, 0.0, 0.0, 1.0);
  #endif
}`;

const ENV_VS = /* glsl */ `
${LIGHT_GLSL}
varying vec3 vW;
void main() {
  vec4 w = modelMatrix * vec4(position, 1.0);
  vW = w.xyz;
  // Highest point along the sun ray wins the depth test.
  gl_Position = vec4(lightUV(w.xyz) * 2.0 - 1.0, clamp((uWaterY + 0.5 - w.y) / (uWaterY + 1.5) * 2.0 - 1.0, -1.0, 1.0), 1.0);
}`;
const ENV_FS = /* glsl */ `
uniform float uWaterY;
varying vec3 vW;
void main() {
  if (vW.y > uWaterY + 0.03) discard; // submerged receivers only
  gl_FragColor = vec4(vW, 1.0);
}`;

const MASK_FS = /* glsl */ `
uniform sampler2D tHeight;
uniform vec3 uDomain;
uniform float uWaterY;
void main() {
  vec2 uv = gl_FragCoord.xy / resolution;
  vec4 H = texture2D(tHeight, uv);
  vec2 p = uDomain.xy + uv * uDomain.z;
  float water = H.a < 0.5 || H.r < uWaterY - 0.03 ? 1.0 : 0.0; // H.a = 0: open seam between floor slabs, still water
  // Absorbing sponge along the two open glass faces (z = 5 and x = 5, z > 2.8).
  float sponge = max(smoothstep(4.55, 5.0, p.y) * step(-2.95, p.x), smoothstep(4.55, 5.0, p.x) * step(2.75, p.y));
  gl_FragColor = vec4(water, sponge, water * max(uWaterY - H.r, 0.0), 1.0);
}`;

// Tileable micro-wave gradient: integer-frequency modes, power-law spectrum, spread around the wind.
const MICRO_FS = (modes) => /* glsl */ `
float h1(float n) { return fract(sin(n * 12.9898 + 4.1414) * 43758.5453); }
void main() {
  vec2 uv = gl_FragCoord.xy / resolution;
  vec2 g = vec2(0.0);
  for (int i = 0; i < ${modes}; i++) {
    float fi = float(i);
    float ang = 0.64 + (h1(fi + 1.0) - 0.5) * 2.7;
    float km = mix(3.0, 30.0, pow(h1(fi + 7.3), 1.7));
    vec2 n = floor(vec2(cos(ang), sin(ang)) * km + 0.5);
    if (dot(n, n) < 0.5) n = vec2(2.0, 1.0);
    float a = pow(length(n), -1.45);
    g += a * 6.2831853 * n * cos(6.2831853 * dot(n, uv) + h1(fi + 13.7) * 6.2831853);
  }
  gl_FragColor = vec4(g * ${(0.05 * Math.sqrt(64 / modes)).toFixed(4)}, 0.0, 1.0); // random-phase sum grows ~sqrt(modes)
}`;

// ---------- Pass 1: wave equation ----------
const SIM_FS = /* glsl */ `
uniform sampler2D tMask;
uniform float uDt, uC, uDx, uDamp, uStep, uT, uDrops, uWind;
uniform vec3 uDomain;
uniform vec4 uImp[8];
float hash13(vec3 p3) { p3 = fract(p3 * 0.1031); p3 += dot(p3, p3.zyx + 31.32); return fract((p3.x + p3.y) * p3.z); }
void main() {
  vec2 px = 1.0 / resolution;
  vec2 uv = gl_FragCoord.xy * px;
  vec4 m = texture2D(tMask, uv);
  if (m.r < 0.5) { gl_FragColor = vec4(0.0); return; }
  vec4 s = texture2D(tSim, uv);
  float h = s.r;
  vec4 nb = vec4(texture2D(tSim, uv - vec2(px.x, 0.0)).r, texture2D(tSim, uv + vec2(px.x, 0.0)).r,
                 texture2D(tSim, uv - vec2(0.0, px.y)).r, texture2D(tSim, uv + vec2(0.0, px.y)).r);
  vec4 nm = vec4(texture2D(tMask, uv - vec2(px.x, 0.0)).r, texture2D(tMask, uv + vec2(px.x, 0.0)).r,
                 texture2D(tMask, uv - vec2(0.0, px.y)).r, texture2D(tMask, uv + vec2(0.0, px.y)).r);
  nb = mix(vec4(h), nb, step(0.5, nm)); // rock neighbour mirrors h: zero normal flow, waves bounce off walls and steps
  float c = uC * clamp(sqrt(m.b / 0.9), 0.35, 1.0); // shallow treads slow the waves (c ~ sqrt(g d))
  float lap = (nb.x + nb.y + nb.z + nb.w - 4.0 * h) / (uDx * uDx);
  vec2 p = uDomain.xy + uv * uDomain.z;

  float f = 0.0;
  for (int i = 0; i < 8; i++) { vec4 q = uImp[i]; vec2 d = p - q.xy; f += q.w * exp(-dot(d, d) / (q.z * q.z)); }
  // Fine drops / leaf touches: at most one per 0.4 m cell per step.
  vec2 cell = floor(p / 0.4);
  float sk = mod(uStep, 4099.0);
  for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
    vec2 cc = cell + vec2(float(i), float(j));
    if (hash13(vec3(cc, sk)) < uDrops) {
      vec2 c0 = (cc + vec2(hash13(vec3(cc, sk + 0.37)), hash13(vec3(cc, sk + 0.71)))) * 0.4;
      float r = 0.035 + 0.045 * hash13(vec3(cc.yx, sk + 0.13));
      vec2 d = p - c0;
      f -= 0.22 * exp(-dot(d, d) / (r * r));
    }
  }
  // Breeze: weak pressure trains travelling at the wave speed, modulated by slow gusts.
  float gust = 0.55 + 0.45 * sin(dot(p, vec2(0.61, 0.35)) - uT * 0.31 + 1.7 * sin(p.y * 0.83 + uT * 0.17));
  float w = sin(dot(p, vec2(9.1, 6.4)) - uT * uC * 11.1) + 0.8 * sin(dot(p, vec2(5.0, 9.6)) - uT * uC * 10.8 + 1.3)
          + 0.6 * sin(dot(p, vec2(12.3, 2.1)) - uT * uC * 12.5 + 4.1);
  f += uWind * uDt * gust * gust * w;

  float v = (s.g + uDt * c * c * lap + f) * (1.0 - uDt * (uDamp + m.g * 7.0));
  h = (h + uDt * v) * (1.0 - uDt * 0.06);
  gl_FragColor = vec4(h, v, (nb.y - nb.x) / (2.0 * uDx), (nb.w - nb.z) / (2.0 * uDx));
}`;

// ---------- Pass 2: caustics ----------
const CAUST_VS = /* glsl */ `
${LIGHT_GLSL}
uniform sampler2D uSim, uLightEnv, uMicro, tMask;
uniform vec3 uDomain, uSunDir;
uniform float uIor, uTime, uCausMicro;
varying vec3 vOld, vNew;
varying float vValid;
void main() {
  vec2 suv = (position.xz - uDomain.xy) / uDomain.z; // mirrored-repeat: beyond the cut the pool continues
  vec4 s = texture2D(uSim, suv);
  float wet = texture2D(tMask, suv).r;
  // Two tiles at incommensurate scales and angles, so neither the tiling nor the integer modes line up with the axes.
  vec2 q1 = mat2(0.93, 0.36, -0.36, 0.93) * position.xz, q2 = mat2(0.82, -0.57, 0.57, 0.82) * position.xz;
  vec2 g = s.ba + (mat2(0.93, -0.36, 0.36, 0.93) * textureLod(uMicro, q1 / 1.7 + vec2(0.03, 0.02) * uTime, MICRO_LOD).rg / 1.7
                 + mat2(0.82, 0.57, -0.57, 0.82) * textureLod(uMicro, q2 / 0.73 + vec2(0.37, 0.61) - vec2(0.02, 0.035) * uTime, MICRO_LOD).rg / 0.73) * uCausMicro;
  vec3 N = normalize(vec3(-g.x, 1.0, -g.y));
  vec3 L = normalize(uSunDir);
  vec3 S = vec3(position.x, uWaterY + s.r, position.z);
  vec4 e0 = texture2D(uLightEnv, lightUV(vec3(position.x, uWaterY, position.z)));
  vOld = e0.xyz; // where the unrefracted sun ray lands
  vec3 R = refract(-L, N, 1.0 / uIor);
  float tMax = (S.y + 0.6) / max(-R.y, 0.2);
  float dt = tMax / 22.0, tPrev = 0.0, dPrev = 1.0, t = tMax, found = 0.0;
  for (int i = 1; i <= 22; i++) {
    float ti = dt * float(i);
    vec3 P = S + R * ti;
    vec4 e = texture2D(uLightEnv, lightUV(P));
    float d = e.a > 0.5 ? P.y - e.y : 1.0;
    if (d < 0.0) { t = mix(tPrev, ti, dPrev / (dPrev - d)); found = 1.0; break; }
    tPrev = ti; dPrev = d;
  }
  vNew = S + R * t;
  vValid = found * step(0.5, e0.a) * step(0.5, wet);
  gl_Position = vec4(lightUV(vNew) * 2.0 - 1.0, 0.0, 1.0);
}`;
const CAUST_FS = /* glsl */ `
uniform vec3 uTint;
varying vec3 vOld, vNew;
varying float vValid;
void main() {
  // Derivatives before any discard: they need every lane of the quad alive.
  vec3 dx = dFdx(vNew), dy = dFdy(vNew);
  float oldArea = length(cross(dFdx(vOld), dFdy(vOld)));
  if (vValid < 0.999 || max(length(dx), length(dy)) > CAUST_EDGE) discard; // CAUST_EDGE: triangle bridging a depth step (tread edge, wall foot)
  float newArea = length(cross(dx, dy));
  float intensity = clamp(oldArea / max(newArea, 1e-9), 0.0, 6.0);
  gl_FragColor = vec4(uTint * intensity, 1.0);
}`;

// ---------- Pass 3/4: surface and glass ----------
const VERT = (isWall) => /* glsl */ `
#include <common>
#include <shadowmap_pars_vertex>
uniform sampler2D uSim, uHeightTex;
uniform vec3 uDomain, uWallNormal;
uniform float uWaterY, uTime;
${isWall ? 'attribute float aTop;' : ''}
varying vec3 vWorldPos;
${ANALYTIC_GLSL}
void main() {
  vec4 worldPosition = modelMatrix * vec4(position, 1.0);
  #ifdef WATER_ANALYTIC
  float hS = waveAt(worldPosition.xz, uTime).r;
  #else
  float hS = texture2D(uSim, (worldPosition.xz - uDomain.xy) / uDomain.z).r;
  #endif
  ${isWall ? `if (aTop > 0.5) worldPosition.y = uWaterY + hS;
  else { // glass foot follows the pool bed just inside the pane, so no slab face shows through as a flat strip
    vec4 H = texture2D(uHeightTex, (worldPosition.xz - uWallNormal.xz * 0.05 - uDomain.xy) / uDomain.z);
    #ifdef WATER_ANALYTIC
    H.r = H.r * 12.0 - 1.0;
    #endif
    worldPosition.y = H.a > 0.5 ? min(H.r, uWaterY) - 0.01 : 0.0;
  }` : 'worldPosition.y = uWaterY + hS;'}
  vWorldPos = worldPosition.xyz;
  vec3 transformedNormal = normalMatrix * normal;
  gl_Position = projectionMatrix * viewMatrix * worldPosition;
  #include <shadowmap_vertex>
}`;

const FRAG_COMMON = /* glsl */ `
#include <common>
#include <packing>
#include <bsdfs>
#include <lights_pars_begin>
#include <shadowmap_pars_fragment>
#include <shadowmask_pars_fragment>
${LIGHT_GLSL}
uniform float uTime;
uniform sampler2D uSim, uMicro, uCaustTex;
uniform vec3 uDomain;
uniform sampler2D tSceneColor, tSceneDepth;
uniform vec2 uResolution;
uniform mat4 uProjInv, uCamWorld, projectionMatrix; // ShaderMaterial only declares projectionMatrix in the VS
uniform vec3 uSunDir, uSunColor, uShallow, uDeep, uAbsorb, uSkyLow, uSkyHigh;
uniform float uScatter, uMicroAmp;
varying vec3 vWorldPos;
${ANALYTIC_GLSL}
#ifdef WATER_ANALYTIC
vec4 simAt(vec2 xz) { return waveAt(xz, uTime); }
#else
vec4 simAt(vec2 xz) { return texture2D(uSim, (xz - uDomain.xy) / uDomain.z); }
#endif
vec3 viewPosAt(vec2 uv) {
  vec4 v = uProjInv * vec4(uv * 2.0 - 1.0, texture2D(tSceneDepth, uv).r * 2.0 - 1.0, 1.0);
  return v.xyz / v.w;
}
vec3 worldPosAt(vec2 uv) { return (uCamWorld * vec4(viewPosAt(uv), 1.0)).xyz; }
#ifdef WATER_ANALYTIC
uniform sampler2D uHeightTex;
// No scene copy: the water path is marched against the baked bed height (8-bit, y in [-1, 11] m).
float bedThick(vec3 o, vec3 d) {
  float t = 0.0;
  for (int i = 0; i < 16; i++) {
    vec3 q = o + d * (t + 0.35);
    vec4 H = textureLod(uHeightTex, (q.xz - uDomain.xy) / uDomain.z, 0.0);
    if (q.y < (H.a > 0.5 ? H.r * 12.0 - 1.0 : 0.0) || q.y > uWaterY + 0.05) break;
    t += 0.35;
  }
  return t + 0.18;
}
// Jade water colour over the floor the main pass already drew, premultiplied.
// shortcut: one blend alpha for all channels (driven by the red loss), so the jade tint rides on the overlay colour; per-channel would need a second draw.
vec4 waterOver(float thick, float shadow) {
  vec3 T = exp(-uAbsorb * thick);
  // Alpha follows the overall (luminance-ish) loss, not the red loss: deep paths would otherwise turn into a flat milky veil.
  // The overlay is the same in-scatter as waterBody, so depth darkens toward uDeep like the gpgpu path.
  float a = 1.0 - dot(T, vec3(0.5, 0.4, 0.1));
  return vec4(mix(uShallow, uDeep, smoothstep(0.3, 4.0, thick)) * mix(0.45, 0.85, shadow) * a, a);
}
#endif
// Beer-Lambert path through the water plus in-scattered jade light (dimmer in shade).
vec3 waterBody(vec3 refr, float thick, float shadow) {
  vec3 T = exp(-uAbsorb * thick);
  vec3 inscatter = mix(uShallow, uDeep, smoothstep(0.4, 4.5, thick)) * mix(0.5, 1.0, shadow);
  return refr * T + inscatter * (1.0 - T) * uScatter;
}
// Low reflections see dark cliffs and canopy; only steep facets reach the bright sky through the trees.
vec3 envColor(vec3 R) { return mix(uSkyLow, uSkyHigh, smoothstep(0.66, 0.9, R.y)); }
// Valve-style dual-phase scrolling of the tileable micro-wave gradient, two scales.
vec2 microLayer(vec2 p, float S, vec2 flow, float t, vec2 off) {
  float ph = fract(t), ph2 = fract(t + 0.5);
  vec2 a = texture2D(uMicro, p / S + flow * ph).rg, b = texture2D(uMicro, p / S + flow * ph2 + off).rg;
  return mix(b, a, 1.0 - abs(1.0 - 2.0 * ph)) / S;
}
vec2 microGrad(vec2 p, float t) {
  #ifdef WATER_ANALYTIC
  return (waveAt(p * 3.7, t * 1.9).ba * 3.7 + 0.6 * waveAt(p.yx * 6.1 + 1.3, t * 2.6).ba * 6.1) * uMicroAmp;
  #else
  return (microLayer(p, 1.7, vec2(0.21, 0.13), t * 0.11, vec2(0.37, 0.61))
        + 0.8 * microLayer(p, 0.73, vec2(-0.12, 0.24), t * 0.17 + 0.3, vec2(0.53, 0.29))) * uMicroAmp;
  #endif
}
// Reoriented normal mapping of the micro detail onto the physical macro normal (tangent space z-up = world y).
vec3 rnm(vec2 gMacro, vec2 gMicro) {
  vec3 t = normalize(vec3(-gMacro, 1.0)) + vec3(0.0, 0.0, 1.0);
  vec3 u = normalize(vec3(-gMicro, 1.0)) * vec3(-1.0, -1.0, 1.0);
  vec3 r = t * dot(t, u) / t.z - u;
  return normalize(vec3(r.x, r.z, r.y));
}
`;

const SURFACE_FRAG = /* glsl */ `
${FRAG_COMMON}
void main() {
  vec2 p = vWorldPos.xz;
  vec4 s = simAt(p);
  vec3 N = rnm(s.ba, microGrad(p, uTime));
  vec3 V = normalize(cameraPosition - vWorldPos);
  vec2 uv = gl_FragCoord.xy / uResolution;
  float shadow = getShadowMask();

  #ifdef WATER_ANALYTIC
  vec4 w = waterOver(bedThick(vWorldPos, refract(-V, N, 0.75)), shadow);
  vec3 col = w.rgb;
  float a = w.a;
  #else
  // Screen-space refraction: shift by the difference between the perturbed and the flat refracted ray.
  float waterZ = -(viewMatrix * vec4(vWorldPos, 1.0)).z;
  float d0 = clamp(distance(worldPosAt(uv), vWorldPos), 0.0, 2.5);
  vec4 c1 = projectionMatrix * viewMatrix * vec4(vWorldPos + refract(-V, N, 0.75) * d0, 1.0);
  vec4 c0 = projectionMatrix * viewMatrix * vec4(vWorldPos + refract(-V, vec3(0.0, 1.0, 0.0), 0.75) * d0, 1.0);
  vec2 ruv = clamp(uv + (c1.xy / c1.w - c0.xy / c0.w) * 0.5, 0.001, 0.999);
  if (-viewPosAt(ruv).z < waterZ + 0.02) ruv = uv; // would pick up something in front of the water
  float thick = min(distance(worldPosAt(ruv), vWorldPos), 14.0);
  vec3 col = waterBody(texture2D(tSceneColor, ruv).rgb, thick, shadow);
  float a = 1.0;
  #endif

  // col is premultiplied by a from here on (a = 1 with the scene copy).
  vec3 R = reflect(-V, N);
  float F = 0.02 + 0.98 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
  col = mix(col, envColor(R) * mix(0.55, 1.0, shadow), F);
  a = mix(a, 1.0, F);
  vec3 L = normalize(uSunDir);
  col += uSunColor * pow(max(dot(N, normalize(L + V)), 0.0), 700.0) * 5.0 * shadow;

  // Aerated water only where the simulated surface is genuinely steep (dive entry, hard strokes).
  float slope = length(s.ba);
  float froth = smoothstep(0.35, 0.9, slope) * smoothstep(0.35, 0.7, fract(sin(dot(floor(p * 60.0), vec2(12.9898, 78.233))) * 43758.5453));
  col = mix(col, vec3(0.80, 0.92, 0.90) * mix(0.5, 1.0, shadow), froth * 0.5);
  a = mix(a, 1.0, froth * 0.5);

  gl_FragColor = vec4(col / a, a);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

const WALL_FRAG = /* glsl */ `
${FRAG_COMMON}
uniform vec3 uWallNormal;
void main() {
  vec2 uv = gl_FragCoord.xy / uResolution;
  vec3 V = normalize(cameraPosition - vWorldPos);
  vec3 dir = -V;
  float dTop = uWaterY + simAt(vWorldPos.xz).r - vWorldPos.y;
  #ifdef WATER_ANALYTIC
  vec4 w = waterOver(bedThick(vWorldPos, dir), 1.0);
  vec3 col = w.rgb; // premultiplied
  float a = w.a;
  #else
  // Flat glass: the scene behind is seen straight through, tinted by the water path.
  float thick = min(distance(worldPosAt(uv), vWorldPos), 14.0);
  vec3 col = waterBody(texture2D(tSceneColor, uv).rgb, thick, 1.0);
  float a = 1.0;
  // Faint shafts: the caustic light field integrated along the view ray inside the water.
  float len = min(thick, 4.0);
  vec3 sh = vec3(0.0);
  for (int i = 0; i < 8; i++) {
    vec3 q = vWorldPos + dir * len * (float(i) + 0.5) / 8.0;
    sh += textureLod(uCaustTex, lightUV(q), 3.0).rgb * exp(-max(uWaterY - q.y, 0.0) * 0.4);
  }
  col += vec3(0.006, 0.024, 0.020) * sh * len / 8.0;
  #endif

  float F = 0.04 + 0.96 * pow(1.0 - max(dot(uWallNormal, V), 0.0), 5.0);
  col = mix(col, envColor(reflect(dir, uWallNormal)), F * 0.35);
  a = mix(a, 1.0, F * 0.35);

  // Hairlines (~1 px at any zoom): meniscus following the simulated surface, and the vertical corner edge.
  float men = exp(-abs(dTop) / max(fwidth(dTop) * 0.8, 1e-5)) * 0.32;
  float corner = dot(vec2(${GLASS.toFixed(2)}) - vWorldPos.xz, uWallNormal.zx);
  float edge = exp(-abs(corner) / max(fwidth(corner) * 0.8, 1e-5)) * 0.22;
  col += vec3(0.82, 0.96, 0.92) * (men + edge);
  a = min(1.0, a + men + edge);

  gl_FragColor = vec4(col / a, a);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

function gridLine(a, b, step) {
  const n = Math.ceil((b - a) / step);
  return Array.from({ length: n + 1 }, (_, i) => (i === n ? b : a + ((b - a) * i) / n));
}

function surfaceGeometry(xs, zs) {
  const pos = [], idx = [];
  for (const z of zs) for (const x of xs) pos.push(x, WATER_Y, z);
  const w = xs.length;
  for (let j = 0; j < zs.length - 1; j++) for (let i = 0; i < w - 1; i++) {
    const a = j * w + i, b = a + 1, c = a + w, d = c + 1;
    idx.push(a, c, b, b, c, d);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(pos.map((_, k) => (k % 3 === 1 ? 1 : 0)), 3));
  g.setIndex(idx);
  return g;
}

// Vertical strip whose top vertices share the surface grid's edge vertices exactly.
function wallGeometry(line, toXYZ, normal) {
  const pos = [], top = [], idx = [];
  for (const s of line) {
    pos.push(...toXYZ(s, 0)); top.push(0);
    pos.push(...toXYZ(s, WATER_Y)); top.push(1);
  }
  for (let i = 0; i < line.length - 1; i++) {
    const a = i * 2, b = a + 1, c = a + 2, d = a + 3;
    idx.push(a, c, b, b, c, d);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(line.flatMap(() => [...normal, ...normal]), 3));
  g.setAttribute('aTop', new THREE.Float32BufferAttribute(top, 1));
  g.setIndex(idx);
  const p = g.attributes.position;
  const v0 = new THREE.Vector3().fromBufferAttribute(p, 0), v1 = new THREE.Vector3().fromBufferAttribute(p, 2), v2 = new THREE.Vector3().fromBufferAttribute(p, 1);
  if (v1.sub(v0).cross(v2.sub(v0)).dot(new THREE.Vector3(...normal)) < 0) { for (let i = 0; i < idx.length; i += 3) [idx[i + 1], idx[i + 2]] = [idx[i + 2], idx[i + 1]]; g.setIndex(idx); }
  return g;
}


export function createWater(renderer, scene, camera, { mobile = false, analytic = false } = {}) {
  const Q = mobile ? TIERS.mobile : TIERS.desktop;
  const gl = renderer.getContext(), ext = renderer.extensions;
  const fboOK = (target) => {
    renderer.setRenderTarget(target);
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    renderer.setRenderTarget(null);
    return ok;
  };
  const colorFloat = ext.has('EXT_color_buffer_float'), colorHalf = colorFloat || ext.has('EXT_color_buffer_half_float');
  const TYPE = !mobile && colorFloat && ext.has('OES_texture_float_linear') ? THREE.FloatType : THREE.HalfFloatType;
  let mode = analytic || !colorHalf ? 'analytic' : 'gpgpu';
  // These passes own the frame: one shadow refresh per frame, and stats summed over every pass.
  renderer.shadowMap.autoUpdate = false;
  renderer.info.autoReset = false;

  const mirror = THREE.MirroredRepeatWrapping;
  const rtOpts = (type, filter, extra = {}) => ({ type, minFilter: filter, magFilter: filter, wrapS: THREE.ClampToEdgeWrapping, wrapT: THREE.ClampToEdgeWrapping, ...extra });
  const passCam = new THREE.OrthographicCamera(-100, 100, 100, -100, -1000, 1000); // positions are emitted in clip space directly
  const causticScene = new THREE.Scene();
  let gpu = null, simVar, simU, zero, heightRT, wetMaskRT, lightEnvRT, microRT, microMat, causticsRT;

  if (mode === 'gpgpu') {
    const made = [];
    const keep = (o) => (made.push(o), o);
    try {
      gpu = keep(new GPUComputationRenderer(Q.sim, Q.sim, renderer).setDataType(TYPE));
      // Pass 0 targets.
      heightRT = keep(new THREE.WebGLRenderTarget(Q.sim, Q.sim, rtOpts(TYPE, THREE.NearestFilter)));
      wetMaskRT = keep(gpu.createRenderTarget(Q.sim, Q.sim, mirror, mirror, THREE.NearestFilter, THREE.NearestFilter));
      lightEnvRT = keep(new THREE.WebGLRenderTarget(Q.env, Q.env, rtOpts(TYPE, THREE.LinearFilter)));
      microRT = keep(new THREE.WebGLRenderTarget(Q.micro, Q.micro, { type: THREE.HalfFloatType, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: true, depthBuffer: false }));
      causticsRT = keep(new THREE.WebGLRenderTarget(Q.caust, Q.caust, { type: THREE.HalfFloatType, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: true, depthBuffer: false }));
      // Probe before anything renders into them: an incomplete float FBO only shows up as GL errors otherwise.
      if (![heightRT, wetMaskRT, lightEnvRT, microRT, causticsRT].every(fboOK)) throw new Error('float framebuffer incomplete');
      microMat = keep(gpu.createShaderMaterial(MICRO_FS(Q.modes)));
      microMat.defines.resolution = `vec2(${Q.micro}.0, ${Q.micro}.0)`;

      // Pass 1.
      simVar = gpu.addVariable('tSim', SIM_FS, gpu.createTexture());
      gpu.setVariableDependencies(simVar, [simVar]);
      Object.assign(simVar, { wrapS: mirror, wrapT: mirror, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter });
      simU = simVar.material.uniforms;
      Object.assign(simU, {
        tMask: { value: wetMaskRT.texture }, uDomain: shared.uDomain,
        uDt: { value: SIM_DT }, uC: { value: WAVE_C }, uDx: { value: DOM.size / Q.sim }, uDamp: { value: 0.45 },
        uStep: { value: 0 }, uT: { value: 0 }, uDrops: { value: 0.0045 }, uWind: { value: 0.04 },
        uImp: { value: Array.from({ length: 8 }, () => new THREE.Vector4()) },
      });
      const err = gpu.init();
      if (err) throw new Error(`GPUComputationRenderer: ${err}`);
      if (!simVar.renderTargets.every(fboOK)) throw new Error('simulation framebuffer incomplete');
      zero = gpu.createTexture();

      // Pass 2: desktop one draw per wavelength; mobile one merged draw with a faint warm sunlight tint.
      const cg = surfaceGeometry(gridLine(LDOM.x0, LDOM.x0 + LDOM.size, LDOM.size / (Q.grid - 1)), gridLine(LDOM.z0, LDOM.z0 + LDOM.size, LDOM.size / (Q.grid - 1)));
      const causMicro = { value: 0.07 }; // focal length of the micro ripples lands near the 2.5-2.8 m floor
      Q.iors.forEach((ior, i) => {
        const m = new THREE.ShaderMaterial({
          // Edge test is per RT texel; MICRO_LOD keeps the micro ripples at the same blur (64^2) for any micro size.
          defines: { CAUST_EDGE: (0.06 * 1024 / Q.caust).toFixed(3), MICRO_LOD: Math.log2(Q.micro / 64).toFixed(1) },
          uniforms: { ...shared, uMicro: { value: microRT.texture }, tMask: { value: wetMaskRT.texture }, uIor: { value: ior }, uCausMicro: causMicro,
            uTint: { value: Q.iors.length > 1 ? new THREE.Vector3(i === 0, i === 1, i === 2) : new THREE.Vector3(1.04, 1.0, 0.92) } },
          vertexShader: CAUST_VS, fragmentShader: CAUST_FS,
          blending: THREE.AdditiveBlending, transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide,
        });
        const mesh = new THREE.Mesh(cg, m);
        mesh.frustumCulled = false;
        causticScene.add(mesh);
      });
      shared.uCaustTex.value = causticsRT.texture;
      shared.uLightEnv.value = lightEnvRT.texture;
    } catch (e) {
      console.warn(`Water: ${e.message}; switching to the analytic fallback.`);
      made.forEach((o) => o.dispose());
      gpu = null;
      mode = 'analytic';
    }
  }
  if (mode === 'analytic') {
    heightRT = new THREE.WebGLRenderTarget(Q.sim, Q.sim, rtOpts(THREE.UnsignedByteType, THREE.NearestFilter));
    // Receivers keep their maths: flat light (0.63 * uCaustic ~ 1) and no depth residual (a = 0).
    const flat = new THREE.DataTexture(new Uint8Array([160, 160, 160, 0]), 1, 1);
    flat.needsUpdate = true;
    shared.uCaustTex.value = shared.uLightEnv.value = flat;
  }
  const defines = mode === 'analytic' ? { WATER_ANALYTIC: '' } : {};

  // Pass 3/4. The scene copy may be smaller than the screen; uResolution stays the drawing-buffer size so uv lines up.
  // The analytic fallback has no scene copy: its water blends over the main pass.
  const size = renderer.getDrawingBufferSize(new THREE.Vector2());
  const rs = (v) => Math.max(1, Math.round(v * Q.refr));
  let rt = null;
  if (mode === 'gpgpu') {
    for (const [type, samples] of [[colorHalf ? THREE.HalfFloatType : THREE.UnsignedByteType, Q.samples], [colorHalf ? THREE.HalfFloatType : THREE.UnsignedByteType, 0], [THREE.UnsignedByteType, 0]]) {
      rt = new THREE.WebGLRenderTarget(rs(size.x), rs(size.y), { type, samples });
      rt.depthTexture = new THREE.DepthTexture(rs(size.x), rs(size.y), THREE.UnsignedIntType);
      rt.resolveDepthBuffer = true;
      if (fboOK(rt)) break;
      rt.dispose();
      rt = null;
    }
    if (!rt) throw new Error('无法创建水面折射渲染目标（framebuffer incomplete）');
  }

  const pass = () => ({ triangles: 0, calls: 0 });
  const info = {
    mode, simType: gpu ? (TYPE === THREE.FloatType ? 'Float32' : 'Float16') : 'none',
    simSize: gpu ? Q.sim : 0, causticsSize: gpu ? Q.caust : 0, causticsGrid: gpu ? Q.grid : 0, causticsPasses: gpu ? Q.iors.length : 0,
    receiverSize: gpu ? Q.env : 0, microSize: gpu ? Q.micro : 0, surfaceGrid: Q.surf,
    refractionScale: rt ? Q.refr : 0, refractionSamples: rt?.samples ?? 0, refractionType: rt ? (rt.texture.type === THREE.HalfFloatType ? 'Float16' : 'RGBA8') : 'none',
    dt: SIM_DT, c: WAVE_C,
    passes: { caustics: pass(), shadow: pass(), refraction: pass(), main: pass() }, // last frame

  };

  const own = {
    tSceneColor: { value: rt?.texture ?? null },
    tSceneDepth: { value: rt?.depthTexture ?? null },
    uResolution: { value: size.clone() },
    uProjInv: { value: camera.projectionMatrixInverse },
    uCamWorld: { value: camera.matrixWorld },
    uHeightTex: { value: heightRT.texture },
    uMicro: { value: microRT?.texture ?? null },
    uMicroAmp: { value: 0.13 },
    uSunColor: { value: new THREE.Color(1.0, 0.86, 0.62).multiplyScalar(3.0) },
    uShallow: { value: new THREE.Color('#20a88c') },
    uDeep: { value: new THREE.Color('#04352d') },
    uAbsorb: { value: new THREE.Vector3(0.75, 0.085, 0.10) },
    uScatter: { value: 0.75 },
    uSkyLow: { value: new THREE.Color('#2e4238') },
    uSkyHigh: { value: new THREE.Color('#9cc4d4').multiplyScalar(1.6) },
  };
  const makeMat = (vert, frag, extra = {}) => {
    const uniforms = THREE.UniformsUtils.merge([THREE.UniformsLib.lights, { uWallNormal: { value: new THREE.Vector3() } }]);
    Object.assign(uniforms, shared, own, extra);
    return new THREE.ShaderMaterial({ defines, uniforms, vertexShader: vert, fragmentShader: frag, lights: true, transparent: !rt });
  };
  const STEP = DOM.size / (Q.surf - 1);
  const xs = gridLine(DOM.x0, GLASS, STEP), zs = gridLine(DOM.z0, GLASS, STEP);
  const group = new THREE.Group();
  group.name = 'Water';
  const surface = new THREE.Mesh(surfaceGeometry(xs, zs), makeMat(VERT(false), SURFACE_FRAG));
  surface.receiveShadow = true;
  const wallZ = new THREE.Mesh(
    wallGeometry([-2.9, ...xs.filter((x) => x > -2.9)], (s, y) => [s, y, GLASS], [0, 0, 1]),
    makeMat(VERT(true), WALL_FRAG, { uWallNormal: { value: new THREE.Vector3(0, 0, 1) } }));
  const wallX = new THREE.Mesh(
    wallGeometry([2.8, ...zs.filter((z) => z > 2.8)], (s, y) => [GLASS, y, s], [1, 0, 0]),
    makeMat(VERT(true), WALL_FRAG, { uWallNormal: { value: new THREE.Vector3(1, 0, 0) } }));
  for (const m of [surface, wallZ, wallX]) { m.frustumCulled = false; group.add(m); }
  scene.add(group);

  let simK = null; // index of the last simulated step (time = k * SIM_DT)
  function reset() {
    for (const t of simVar.renderTargets) gpu.renderTexture(zero, t);
    gpu.currentTextureIndex = 0;
  }
  function step(k, impulses) {
    const t = k * SIM_DT;
    simU.uStep.value = k; simU.uT.value = t;
    const imp = impulses ? impulses(t) : [];
    simU.uImp.value.forEach((v, i) => (imp[i] ? v.set(imp[i][0], imp[i][1], imp[i][2], imp[i][3] * SIM_DT) : v.set(0, 0, 1, 0)));
    gpu.compute();
  }

  return {
    group,
    uniforms: own,
    info,
    // Pass 0: run after the quarry is loaded, and again after a lost WebGL context comes back (GPU caches are gone).
    bake(quarry) {
      L.copy(shared.uSunDir.value).normalize();
      shared.uShear.value.set(L.x / L.y, L.z / L.y);
      const parent = quarry.parent, tmp = new THREE.Scene();
      tmp.add(quarry);
      const prevClear = renderer.getClearColor(new THREE.Color()), prevAlpha = renderer.getClearAlpha();
      renderer.setClearColor(0x000000, 0);
      const passes = [[heightRT, HEIGHT_VS, HEIGHT_FS]];
      if (gpu) passes.push([lightEnvRT, ENV_VS, ENV_FS]);
      for (const [target, vs, fs] of passes) {
        tmp.overrideMaterial = new THREE.ShaderMaterial({ defines, uniforms: { ...shared }, vertexShader: vs, fragmentShader: fs, side: THREE.DoubleSide });
        renderer.setRenderTarget(target);
        renderer.clear();
        renderer.render(tmp, passCam);
        tmp.overrideMaterial.dispose();
      }
      renderer.setRenderTarget(null);
      renderer.setClearColor(prevClear, prevAlpha);
      parent.add(quarry);
      if (gpu) {
        const maskMat = gpu.createShaderMaterial(MASK_FS, { tHeight: { value: heightRT.texture }, uDomain: shared.uDomain, uWaterY: shared.uWaterY });
        gpu.doRenderTarget(maskMat, wetMaskRT);
        maskMat.dispose();
        gpu.doRenderTarget(microMat, microRT);
      }
      simK = null;
    },
    // Fixed-step simulation up to time t. A jump (seek, loop) restarts with a deterministic warm-up.
    update(t, impulses) {
      if (!gpu) return; // analytic surface is a function of uTime
      const target = Math.floor(t / SIM_DT + 1e-6);
      let n = MAX_STEPS;
      if (simK === null || target < simK || target - simK > 30) {
        reset();
        simK = target - Q.warm;
        n = Infinity;
      }
      while (simK < target && n-- > 0) step(++simK, impulses);
      simK = target; // live mode: drop steps beyond MAX_STEPS rather than stall
      shared.uSim.value = gpu.getCurrentRenderTarget(simVar).texture;
    },
    setSize(w, h) {
      rt?.setSize(rs(w), rs(h));
      own.uResolution.value.set(w, h);
    },
    render() {
      const r = renderer.info.render;
      renderer.info.reset();
      const measure = (k, draw) => {
        const t = r.triangles, c = r.calls;
        draw();
        info.passes[k] = { triangles: r.triangles - t, calls: r.calls - c };
      };
      measure('caustics', () => {
        if (!gpu) return;
        renderer.setRenderTarget(causticsRT);
        renderer.clear();
        renderer.render(causticScene, passCam);
        renderer.setRenderTarget(null);
      });
      const mask = camera.layers.mask;
      measure('shadow', () => {
        // The camera sees only the lights, the shadow camera (own layer mask) every caster; one map per frame for both passes.
        renderer.shadowMap.needsUpdate = true;
        camera.layers.set(LIGHT_LAYER);
        renderer.autoClear = false;
        renderer.render(scene, camera);
        renderer.autoClear = true;
        camera.layers.mask = mask;
      });
      measure('refraction', () => {
        if (!rt) return;
        group.visible = false;
        camera.layers.disable(DRY_LAYER);
        renderer.setRenderTarget(rt);
        renderer.clear();
        renderer.render(scene, camera);
        renderer.setRenderTarget(null);
        camera.layers.mask = mask;
        group.visible = true;
      });
      measure('main', () => renderer.render(scene, camera));
    },
  };
}
const L = new THREE.Vector3();
