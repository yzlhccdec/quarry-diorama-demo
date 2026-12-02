// Builds public/assets-mobile/*.glb + manifest.json from public/assets/*.glb, then self-checks the output.
// Deps are installed outside the project: OPT_TOOLS=/path/to/node_modules (default below).
import { createRequire } from 'node:module';
import { mkdirSync, statSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const optToolsDir = process.env.OPT_TOOLS || resolve(homedir(), 'tmp/quarry-mobile/opt-tools/node_modules');
const require = createRequire(`${optToolsDir}/`);
const { NodeIO } = require('@gltf-transform/core');
const { ALL_EXTENSIONS, EXTMeshoptCompression, EXTTextureWebP, KHRMeshQuantization } = require('@gltf-transform/extensions');
const { weldPrimitive, compactPrimitive, compressTexture, reorder, quantize, prune, dedup } = require('@gltf-transform/functions');
const { MeshoptDecoder, MeshoptEncoder, MeshoptSimplifier } = require('meshoptimizer');
const sharp = require('sharp');

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const SRC = resolve(ROOT, 'public/assets');
const OUT = resolve(ROOT, 'public/assets-mobile');
const ALLOWED_EXT = new Set(['KHR_mesh_quantization', 'EXT_meshopt_compression', 'EXT_texture_webp']);
const VRAM_LIMIT = 160 * 2 ** 20; // textures only; mobile RTs (DPR 2, 4x MSAA canvas, 2048 shadow) add ~80-90 MiB toward the 240 MiB total
const SIZE_LIMIT = 11 * 2 ** 20;

// Per file: texture size by name (first match wins; null = keep), per-node simplify, which attributes to quantize.
// Positions are only quantized on the quarry: tree wind and character bbox scaling read raw local positions.
const PLAN = {
  quarry_block: {
    tex: [[/quarry_[AB]_diffuse/, 2048, 85], [/quarry_[AB]_normal/, 2048, 92], [/quarry_C_(diffuse|normal)|_orm$/, 1024], [/^(boulder_01|rock_moss_set_01)_/, 512]],
    // Boulder scans are near triangle soup (53.6K of 80K edges already open), so LockBorder freezes them;
    // Permissive lets them collapse across seams. They sit underwater and are excluded from the lockBorder rule by brief.
    simplify: [[/^QuarryZone/, { ratio: 0.32, error: 0.01 }], [/^boulder_01_scan_/, { ratio: 0.15, error: 0.01, flags: ['Permissive'] }], [/^rock_moss_set_01_scan_/, { ratio: 0.5, error: 0.01 }]],
    quantize: /.*/,
    tris: [90_000, 125_000],
  },
  tree_foliage: {
    tex: [[/^tree_/, 1024], [/^(leaf_spray_neutral|vine_rgba)$/, 512]],
    simplify: [[/^LeaningTreeTrunk$/, { ratio: 0.5, error: 0.005 }]],
    quantize: /^(NORMAL|TANGENT|TEXCOORD_\d+|COLOR_\d+)$/,
  },
  props: { tex: [], simplify: [], quantize: /^(NORMAL|TEXCOORD_\d+)$/ },
  bicycle: { tex: [[/./, 512]], simplify: [] },
  swinger: { tex: [[/^Color_/, 1024], [/./, 512]], simplify: [] },
  swimmer: { tex: [[/^Color_/, 1024], [/./, 512]], simplify: [] },
};
const NAMES = Object.keys(PLAN);

await Promise.all([MeshoptDecoder.ready, MeshoptEncoder.ready, MeshoptSimplifier.ready]);
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({ 'meshopt.decoder': MeshoptDecoder, 'meshopt.encoder': MeshoptEncoder });

const triCount = (mesh) => mesh.listPrimitives().reduce((s, p) => s + p.getIndices().getCount() / 3, 0);

// Open edges in position-welded topology; a rise after simplify means a new hole or crack.
function openEdges(prim) {
  const pos = prim.getAttribute('POSITION'), idx = prim.getIndices().getArray();
  const key = new Map(), id = new Uint32Array(pos.getCount()), v = [];
  for (let i = 0; i < id.length; i++) {
    const k = pos.getElement(i, v).join(',');
    if (!key.has(k)) key.set(k, key.size);
    id[i] = key.get(k);
  }
  const edges = new Map();
  for (let t = 0; t < idx.length; t += 3) {
    for (let e = 0; e < 3; e++) {
      const a = id[idx[t + e]], b = id[idx[t + (e + 1) % 3]];
      if (a === b) continue;
      const k = a < b ? `${a}_${b}` : `${b}_${a}`;
      edges.set(k, (edges.get(k) || 0) + 1);
    }
  }
  let open = 0;
  for (const n of edges.values()) if (n === 1) open++;
  return open;
}

const isNormalTex = (doc, tex) => doc.getGraph().listParentEdges(tex).some((e) => e.getName() === 'normalTexture');

async function optimize(name) {
  const plan = PLAN[name];
  const doc = await io.read(`${SRC}/${name}.glb`);
  const log = { name, meshes: [], textures: [] };

  for (const node of doc.getRoot().listNodes()) {
    const mesh = node.getMesh();
    const rule = mesh && plan.simplify.find(([re]) => re.test(node.getName()));
    if (!rule) continue;
    const before = triCount(mesh);
    for (const prim of mesh.listPrimitives()) {
      weldPrimitive(prim);
      const open0 = openEdges(prim);
      // Direct call instead of simplifyPrimitive(): it only exposes LockBorder, not Permissive.
      const { ratio, error, flags = ['LockBorder'] } = rule[1];
      const idx = new Uint32Array(prim.getIndices().getArray());
      const [out] = MeshoptSimplifier.simplify(idx, prim.getAttribute('POSITION').getArray(), 3, Math.floor(idx.length * ratio / 3) * 3, error, flags);
      prim.getIndices().setArray(out);
      compactPrimitive(prim);
      const open1 = openEdges(prim);
      if (open1 > open0) throw new Error(`${name}/${node.getName()}: open edges ${open0} -> ${open1} after simplify (hole/crack)`);
    }
    log.meshes.push({ node: node.getName(), before, after: triCount(mesh) });
  }

  if (plan.tex.some(([, size]) => size)) doc.createExtension(EXTTextureWebP).setRequired(true);
  for (const tex of doc.getRoot().listTextures()) {
    const [, size, quality] = plan.tex.find(([re]) => re.test(tex.getName())) ?? [];
    if (!size) continue;
    const q = quality ?? (isNormalTex(doc, tex) ? 90 : 80);
    await compressTexture(tex, { encoder: sharp, targetFormat: 'webp', resize: [size, size], quality: q });
    log.textures.push({ tex: tex.getName(), size, q });
  }

  await doc.transform(dedup(), prune(), reorder({ encoder: MeshoptEncoder, target: 'size' }),
    ...(plan.quantize ? [quantize({ pattern: plan.quantize })] : []));
  // quantize() only declares the extension when it touches POSITION; tree/props quantize normals/UVs only.
  if (plan.quantize) doc.createExtension(KHRMeshQuantization).setRequired(true);
  // FILTER (octahedral normals/tangents) only where geometry is already lossy-quantized; characters stay lossless.
  const method = plan.quantize ? 'FILTER' : 'QUANTIZE';
  doc.createExtension(EXTMeshoptCompression).setRequired(true).setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod[method] });
  await io.write(`${OUT}/${name}.glb`, doc);
  return log;
}

// ---- self-check: re-read output and compare against the original ----
const SLOTS = ['BaseColor', 'Normal', 'MetallicRoughness', 'Occlusion', 'Emissive'];
async function describe(file) {
  const doc = await io.read(file);
  const r = doc.getRoot();
  const tex = {};
  let vram = 0;
  for (const t of r.listTextures()) {
    const img = sharp(Buffer.from(t.getImage()));
    const meta = await img.metadata();
    let alphaMin = 255;
    if (meta.hasAlpha) alphaMin = (await img.stats()).channels[3].min;
    vram += meta.width * meta.height * 4 * 4 / 3; // RGBA8 + full mip chain
    tex[t.getName()] = { w: meta.width, h: meta.height, mime: t.getMimeType(), hasAlpha: meta.hasAlpha, alphaMin };
  }
  return {
    ext: r.listExtensionsUsed().map((e) => e.extensionName),
    nodes: r.listNodes().map((n) => n.getName()).sort(),
    skins: r.listSkins().map((s) => s.listJoints().map((j) => j.getName()).join(',')),
    anims: r.listAnimations().map((a) => `${a.getName()}#${a.listChannels().length}`),
    mats: r.listMaterials().map((m) => `${m.getName()}|${m.getAlphaMode()}|${SLOTS.map((s) => m[`get${s}Texture`]()?.getName() ?? '-').join(',')}`),
    tris: r.listMeshes().reduce((s, m) => s + triCount(m), 0),
    tex, vram,
  };
}

function check(cond, msg) { if (!cond) throw new Error(`CHECK FAILED: ${msg}`); }

mkdirSync(OUT, { recursive: true });
const logs = [];
for (const n of NAMES) { logs.push(await optimize(n)); console.log(`optimized ${n}`, JSON.stringify(logs.at(-1))); }

const manifest = { generated: new Date().toISOString(), mobile: { files: {}, totalBytes: 0 }, desktop: { files: {}, totalBytes: 0 } };
const rows = [];
let vramMobile = 0, vramDesktop = 0;
for (const n of NAMES) {
  const src = `${SRC}/${n}.glb`, out = `${OUT}/${n}.glb`;
  const a = await describe(src), b = await describe(out);
  for (const e of b.ext) check(ALLOWED_EXT.has(e), `${n}: extension ${e} not allowed`);
  check(JSON.stringify(a.nodes) === JSON.stringify(b.nodes), `${n}: node names differ`);
  check(JSON.stringify(a.skins) === JSON.stringify(b.skins), `${n}: skins/joints differ`);
  check(JSON.stringify(a.anims) === JSON.stringify(b.anims), `${n}: animations differ`);
  check(JSON.stringify(a.mats) === JSON.stringify(b.mats), `${n}: materials/texture refs differ`);
  for (const [tn, t] of Object.entries(a.tex)) {
    check(b.tex[tn], `${n}: texture ${tn} missing`);
    if (t.hasAlpha && t.alphaMin < 255) check(b.tex[tn].hasAlpha && b.tex[tn].alphaMin < 255, `${n}: ${tn} lost alpha`);
  }
  if (PLAN[n].tris) check(b.tris >= PLAN[n].tris[0] && b.tris <= PLAN[n].tris[1], `${n}: ${b.tris} tris outside ${PLAN[n].tris}`);
  const sa = statSync(src).size, sb = statSync(out).size;
  manifest.desktop.files[`assets/${n}.glb`] = sa; manifest.desktop.totalBytes += sa;
  manifest.mobile.files[`assets-mobile/${n}.glb`] = sb; manifest.mobile.totalBytes += sb;
  vramDesktop += a.vram; vramMobile += b.vram;
  rows.push({ n, sa, sb, ta: a.tris, tb: b.tris, va: a.vram, vb: b.vram, joints: b.skins.map((s) => s.split(',').length), anims: b.anims, ext: b.ext,
    texA: Object.entries(a.tex).map(([k, t]) => `${k} ${t.w}${t.mime.slice(6)}`), texB: Object.entries(b.tex).map(([k, t]) => `${t.w} ${t.mime.slice(6)}${t.hasAlpha ? ' a' : ''}`) });
}
check(manifest.mobile.totalBytes <= SIZE_LIMIT, `mobile total ${manifest.mobile.totalBytes} > 11 MiB`);
check(vramMobile <= VRAM_LIMIT, `mobile texture VRAM ${(vramMobile / 2 ** 20).toFixed(1)} MiB > 160 MiB`);
manifest.mobile.textureVramMiB = +(vramMobile / 2 ** 20).toFixed(2);
manifest.desktop.textureVramMiB = +(vramDesktop / 2 ** 20).toFixed(2);
writeFileSync(`${OUT}/manifest.json`, `${JSON.stringify(manifest, null, 2)}\n`);

console.log(JSON.stringify({ logs, rows, manifest }, null, 1));
console.log('ALL CHECKS PASSED');
