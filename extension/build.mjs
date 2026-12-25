// Radeon VSR extension build (esbuild).
//   node build.mjs dev   -> dist/       (stable dev Extension ID via manifest "key", inline sourcemaps)
//   node build.mjs cws   -> dist-cws/   (no "key", minified, for first Chrome Web Store upload)
//   node build.mjs test  -> dist/ + dist-test/ (browser GPU test bundle)
import * as esbuild from 'esbuild';
import { copyFile, mkdir, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));
const mode = process.argv[2] ?? 'dev';
if (!['dev', 'cws', 'test'].includes(mode)) {
  console.error(`Unknown build mode "${mode}" (expected dev | cws | test)`);
  process.exit(1);
}

const outdir = path.join(root, mode === 'cws' ? 'dist-cws' : 'dist');
const common = {
  bundle: true,
  target: ['chrome121'],
  loader: { '.wgsl': 'text' },
  minify: mode === 'cws',
  sourcemap: mode === 'cws' ? false : 'inline',
  legalComments: 'inline',
  logLevel: 'warning',
  absWorkingDir: root,
};

await rm(outdir, { recursive: true, force: true });
await mkdir(path.join(outdir, 'assets'), { recursive: true });

await esbuild.build({
  ...common,
  entryPoints: ['src/background.ts'],
  outfile: path.join(outdir, 'background.js'),
  format: 'esm',
});
await esbuild.build({
  ...common,
  entryPoints: ['src/content.ts'],
  outfile: path.join(outdir, 'content.js'),
  format: 'iife',
});

const manifest = JSON.parse(await readFile(path.join(root, 'manifest.json'), 'utf8'));
if (mode === 'cws') delete manifest.key;
await writeFile(path.join(outdir, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');

for (const f of await readdir(path.join(root, 'assets'))) {
  if (f.endsWith('.bin')) await copyFile(path.join(root, 'assets', f), path.join(outdir, 'assets', f));
}
await copyFile(path.join(root, 'THIRD_PARTY_NOTICES.txt'), path.join(outdir, 'THIRD_PARTY_NOTICES.txt'));

if (mode === 'test') {
  const testOut = path.join(root, 'dist-test');
  await rm(testOut, { recursive: true, force: true });
  await esbuild.build({
    ...common,
    entryPoints: ['test/gpu_artcnn_test.ts'],
    outfile: path.join(testOut, 'gpu_artcnn_test.js'),
    format: 'esm',
  });
}

console.log(`[radeon-vsr] extension build "${mode}" -> ${path.relative(root, outdir)}`);
