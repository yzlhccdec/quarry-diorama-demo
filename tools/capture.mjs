// node tools/capture.mjs [outDir] [--mobile] [--metrics=file]  — starts a temporary Vite dev server, renders with headless Chromium, then shuts it down.
//   default:  desktop stills + preview.gif (ONLY=hero,dive,swim,close,quad,gif,dhero,dwater)
//   --mobile: 390x844 portrait with the real HUD (tier auto-detected), the same page rotated to 844x390, and the
//             ?waterFallback=1 analytic water at 390x844.
// Per-shot stats go to --metrics (merged by mode, default <outDir>/capture-metrics.json). Any console/page error, or a
// failed mobile check, makes the exit code non-zero.
import { createServer } from 'vite';
import { chromium } from 'playwright';
import { execFileSync } from 'node:child_process';
import { mkdirSync, rmSync, existsSync, writeFileSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const argv = process.argv.slice(2);
const MOBILE = argv.includes('--mobile');
const out = path.resolve(argv.find((a) => !a.startsWith('--')) || path.join(root, 'renders'));
const metricsFile = path.resolve(argv.find((a) => a.startsWith('--metrics='))?.slice(10) || path.join(out, 'capture-metrics.json'));
const only = process.env.ONLY?.split(',');
const FFMPEG = process.env.FFMPEG || 'ffmpeg';
mkdirSync(out, { recursive: true });

// Hardware WebGL in WSL goes through Mesa's D3D12 driver; fall back to SwiftShader if that is unavailable.
process.env.GALLIUM_DRIVER ??= 'd3d12';
process.env.MESA_D3D12_DEFAULT_ADAPTER_NAME ??= 'NVIDIA';
const GPU_ARGS = ['--use-gl=angle', '--use-angle=gl-egl', '--ignore-gpu-blocklist', '--enable-gpu', '--mute-audio'];
const SOFT_ARGS = ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--mute-audio'];

const server = await createServer({ root, logLevel: 'error', server: { port: 0, host: '127.0.0.1' } });
let browser;
const metrics = { gpu: null, pages: {}, shots: {} };
const problems = [];
const cleanup = async () => { await browser?.close().catch(() => {}); await server.close(); };
process.on('SIGINT', () => cleanup().then(() => process.exit(130)));

try {
  await server.listen();
  const base = server.resolvedUrls.local[0];
  for (const args of [GPU_ARGS, SOFT_ARGS]) {
    browser = await chromium.launch({ headless: true, args });
    const probe = await browser.newPage();
    const gpu = await probe.evaluate(() => {
      const gl = document.createElement('canvas').getContext('webgl2');
      const e = gl?.getExtension('WEBGL_debug_renderer_info');
      return gl ? gl.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : gl.RENDERER) : null;
    });
    await probe.close();
    if (gpu) { console.log('WebGL2:', gpu); metrics.gpu = gpu; break; }
    await browser.close();
    browser = null;
  }
  if (!browser) throw new Error('No WebGL2 in headless Chromium (neither GPU nor SwiftShader).');

  let cur; // { name, page, rec }
  async function open(name, query, size, mobile = false) {
    await cur?.page.context().close();
    const ctx = await browser.newContext({ viewport: { width: size[0], height: size[1] }, deviceScaleFactor: mobile ? 3 : 1, isMobile: mobile, hasTouch: mobile });
    const page = await ctx.newPage();
    const rec = { query, errors: [], glbBytes: 0 };
    page.on('console', (m) => { if (m.type() === 'error') rec.errors.push(m.text()); if (m.type() === 'warning') console.log(`  [warn ${name}]`, m.text().slice(0, 200)); });
    page.on('pageerror', (e) => rec.errors.push(`pageerror: ${e.message}`));
    page.on('response', (r) => { if (r.url().endsWith('.glb')) rec.glbBytes += Number(r.headers()['content-length'] || 0); });
    metrics.pages[name] = rec;
    const t0 = Date.now();
    await page.goto(`${base}${query}`, { waitUntil: 'load' });
    await page.waitForFunction(() => window.__DIORAMA__, null, { timeout: 60000 });
    await page.evaluate(() => window.__DIORAMA__.ready);
    rec.readySeconds = +((Date.now() - t0) / 1000).toFixed(1);
    console.log(`${name}: ready in ${rec.readySeconds}s, ${(rec.glbBytes / 1048576).toFixed(2)} MiB of GLB`);
    cur = { name, page, rec };
  }
  const frame = () => cur.page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  // cam: explicit [az, el, dist, target]; preset: 'hero' | 'water' (fitted by the app); neither: keep the camera.
  async function shot(file, { t, cam, preset, size }) {
    const { page } = cur;
    if (size) { await page.setViewportSize({ width: size[0], height: size[1] }); await frame(); }
    await page.evaluate(([t, cam, preset]) => {
      const D = window.__DIORAMA__;
      if (preset) D.preset(preset); else if (cam) D.setCamera(...cam);
      D.setTime(t);
    }, [t, cam, preset]);
    await frame();
    await page.screenshot({ path: path.join(out, file) });
    const s = await page.evaluate(() => window.__DIORAMA__.getStats());
    metrics.shots[file] = { page: cur.name, viewport: page.viewportSize(), triangles: s.triangles, calls: s.calls, quality: s.quality, waterMode: s.waterMode,
      dpr: s.dpr, simSize: s.simSize, causticsSize: s.causticsSize, refractionScale: s.refractionScale, shadowSize: s.shadowSize, camDist: s.camDist, passes: s.passes, errors: cur.rec.errors.length };
    return s;
  }
  const want = (k) => !only || only.includes(k);
  const HERO = [45, 28, 0];
  const D = [1080, 1350];

  if (!MOBILE) {
    await open('desktop', '?capture=1&quality=desktop', D);
    if (want('hero')) await shot('hero_t2.png', { t: 2, cam: HERO, size: D });
    if (want('dive')) await shot('dive_t7.png', { t: 7.6, cam: [52, 26, 0], size: D });
    if (want('swim')) await shot('swim_t14.png', { t: 14, cam: [40, 33, 0], size: D });
    if (want('close')) await shot('closeup_water.png', { t: 12.5, cam: [36, 15, 17.5, [1.9, 2.1, 3.0]], size: D });
    if (want('dhero')) await shot('desktop_hero.png', { t: 2, preset: 'hero', size: D });
    if (want('dwater')) await shot('desktop_water.png', { t: 12.5, preset: 'water', size: D });
    if (want('quad')) {
      const tiles = [];
      for (const [i, az] of [45, 135, 225, 315].entries()) {
        const f = path.join(out, `_quad${i}.png`);
        await shot(path.basename(f), { t: 3 + i * 3, cam: [az, 28, 0], size: [540, 675] });
        delete metrics.shots[path.basename(f)];
        tiles.push(f);
      }
      execFileSync(FFMPEG, ['-y', '-loglevel', 'error', ...tiles.flatMap((f) => ['-i', f]), '-filter_complex', '[0][1]hstack[a];[2][3]hstack[b];[a][b]vstack', path.join(out, 'orbit_quad.png')]);
      tiles.forEach((f) => rmSync(f));
    }
    if (want('gif')) {
      const dir = path.join(out, '_gif');
      rmSync(dir, { recursive: true, force: true });
      mkdirSync(dir);
      const FPS = 15, N = 68;
      for (let i = 0; i < N; i++) {
        const k = i / (N - 1);
        const f = path.join('_gif', `f${String(i).padStart(3, '0')}.png`);
        await shot(f, { t: 9.2 + i / FPS, cam: [28 + 34 * k, 28, 0], size: [540, 675] });
        delete metrics.shots[f];
      }
      execFileSync(FFMPEG, ['-y', '-loglevel', 'error', '-framerate', String(FPS), '-i', path.join(dir, 'f%03d.png'),
        '-vf', 'split[a][b];[a]palettegen=max_colors=256:stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a', '-loop', '0', path.join(out, 'preview.gif')]);
      rmSync(dir, { recursive: true, force: true });
    }
  } else {
    // No ?quality: a 390-wide touch viewport has to be detected as the mobile tier on its own.
    await open('mobile_portrait', '?capture=1', [390, 844], true);
    await cur.page.evaluate(() => document.body.classList.remove('capture')); // real HUD on screen (and kept clear by the fit)
    const s = await shot('mobile_portrait_hero.png', { t: 2, preset: 'hero' });
    if (s.quality !== 'mobile') problems.push(`auto-detected tier at 390x844 is ${s.quality}, expected mobile`);
    const hud = await cur.page.evaluate(() => {
      const r = document.getElementById('hud').getBoundingClientRect();
      const bs = [...document.querySelectorAll('#hud button')].map((b) => b.getBoundingClientRect());
      return { left: r.left, right: r.right, bottom: r.bottom, viewport: [innerWidth, innerHeight], rows: new Set(bs.map((b) => Math.round(b.top))).size,
        minButtonHeight: Math.min(...bs.map((b) => b.height)), fits: r.left >= 0 && r.right <= innerWidth && r.bottom <= innerHeight && bs.every((b) => b.right <= r.right + 0.5) };
    });
    cur.rec.hud = hud;
    if (!hud.fits || hud.rows !== 1 || hud.minButtonHeight < 44) problems.push(`HUD at 390x844: ${JSON.stringify(hud)}`);
    await shot('mobile_portrait_water.png', { t: 12.5, preset: 'water' });
    await cur.page.evaluate(() => window.__DIORAMA__.preset('hero'));
    // Rotate without asking for a preset: the page has to re-fit on the orientation flip by itself.
    await shot('mobile_landscape_hero.png', { t: 2, size: [844, 390] });

    await open('mobile_fallback', '?capture=1&quality=mobile&waterFallback=1', [390, 844], true);
    const f = await shot('mobile_fallback_hero.png', { t: 2, preset: 'hero' });
    if (f.waterMode !== 'analytic') problems.push(`?waterFallback=1 gave water mode ${f.waterMode}`);
  }
  await cur.page.context().close();

  const errors = Object.values(metrics.pages).flatMap((p) => p.errors);
  const prev = existsSync(metricsFile) ? JSON.parse(readFileSync(metricsFile, 'utf8')) : {};
  writeFileSync(metricsFile, JSON.stringify({ ...prev, [MOBILE ? 'mobile' : 'desktop']: { ...metrics, problems } }, null, 2));
  for (const [f, m] of Object.entries(metrics.shots)) console.log(`${f}: ${m.triangles} tris, ${m.calls} calls, ${m.quality}/${m.waterMode}, dpr ${m.dpr}, errors ${m.errors}`);
  console.log(`console errors: ${errors.length}`);
  errors.slice(0, 10).forEach((e) => console.log('  [error]', e.slice(0, 300)));
  problems.forEach((p) => console.log('  [check failed]', p));
  if (errors.length || problems.length) process.exitCode = 1;
} finally {
  await cleanup();
}
