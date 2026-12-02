// node tools/capture.mjs [outDir]  — starts a temporary Vite dev server, renders stills + preview.gif with headless Chromium, then shuts it down.
import { createServer } from 'vite';
import { chromium } from 'playwright';
import { execFileSync } from 'node:child_process';
import { mkdirSync, rmSync, existsSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const out = path.resolve(process.argv[2] || path.join(root, 'renders'));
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
const errors = [];
const cleanup = async () => { await browser?.close().catch(() => {}); await server.close(); };
process.on('SIGINT', () => cleanup().then(() => process.exit(130)));

try {
  await server.listen();
  const url = `${server.resolvedUrls.local[0]}?capture=1`;
  for (const args of [GPU_ARGS, SOFT_ARGS]) {
    browser = await chromium.launch({ headless: true, args });
    const probe = await browser.newPage();
    const gpu = await probe.evaluate(() => {
      const gl = document.createElement('canvas').getContext('webgl2');
      const e = gl?.getExtension('WEBGL_debug_renderer_info');
      return gl ? gl.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : gl.RENDERER) : null;
    });
    await probe.close();
    if (gpu) { console.log('WebGL2:', gpu); break; }
    await browser.close();
    browser = null;
  }
  if (!browser) throw new Error('No WebGL2 in headless Chromium (neither GPU nor SwiftShader).');

  const page = await browser.newPage({ viewport: { width: 1080, height: 1350 }, deviceScaleFactor: 1 });
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); if (m.type() === 'warning') console.log('  [warn]', m.text().slice(0, 200)); });
  page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`));
  const t0 = Date.now();
  await page.goto(url, { waitUntil: 'load' });
  await page.waitForFunction(() => window.__DIORAMA__, null, { timeout: 60000 });
  await page.evaluate(() => window.__DIORAMA__.ready);
  console.log(`ready in ${((Date.now() - t0) / 1000).toFixed(1)}s`);

  const frame = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  async function shot(file, { t, cam, size = [1080, 1350] }) {
    await page.setViewportSize({ width: size[0], height: size[1] });
    await page.evaluate(([t, cam]) => { window.__DIORAMA__.setCamera(...cam); window.__DIORAMA__.setTime(t); }, [t, cam]);
    await frame();
    await page.screenshot({ path: path.join(out, file) });
  }
  const want = (k) => !only || only.includes(k);
  const HERO = [45, 28, 0];

  if (want('hero')) await shot('hero_t2.png', { t: 2, cam: HERO });
  if (want('dive')) await shot('dive_t7.png', { t: 7.6, cam: [52, 26, 0] });
  if (want('swim')) await shot('swim_t14.png', { t: 14, cam: [40, 33, 0] });
  if (want('close')) await shot('closeup_water.png', { t: 12.5, cam: [36, 15, 17.5, [1.9, 2.1, 3.0]] });
  if (want('quad')) {
    const tiles = [];
    for (const [i, az] of [45, 135, 225, 315].entries()) {
      const f = path.join(out, `_quad${i}.png`);
      await shot(path.basename(f), { t: 3 + i * 3, cam: [az, 28, 0], size: [540, 675] });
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
      await shot(path.join('_gif', `f${String(i).padStart(3, '0')}.png`), { t: 9.2 + i / FPS, cam: [28 + 34 * k, 28, 0], size: [540, 675] });
    }
    execFileSync(FFMPEG, ['-y', '-loglevel', 'error', '-framerate', String(FPS), '-i', path.join(dir, 'f%03d.png'),
      '-vf', 'split[a][b];[a]palettegen=max_colors=256:stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a', '-loop', '0', path.join(out, 'preview.gif')]);
    rmSync(dir, { recursive: true, force: true });
  }
  const stats = await page.evaluate(() => window.__DIORAMA__.getStats());
  writeFileSync(path.join(out, 'capture-log.json'), JSON.stringify({ stats, errors }, null, 2));
  console.log('stats', JSON.stringify(stats));
  console.log(`console errors: ${errors.length}`);
  errors.slice(0, 10).forEach((e) => console.log('  [error]', e.slice(0, 300)));
} finally {
  await cleanup();
}
