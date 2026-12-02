import { rmSync } from 'node:fs';
import { resolve } from 'node:path';

// public/assets/raw holds ~78 MB of source scans the app never loads; drop the copy Vite makes in dist.
function dropRawAssets() {
  let rawDir;
  return {
    name: 'drop-raw-assets',
    apply: 'build',
    configResolved(c) { rawDir = resolve(c.root, c.build.outDir, 'assets/raw'); },
    closeBundle() { rmSync(rawDir, { recursive: true, force: true }); },
  };
}

export default {
  base: './',
  plugins: [dropRawAssets()],
};
