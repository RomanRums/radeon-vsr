// Runs live WebGPU ArtCNN + Display-P3 HDR tests on real Chrome + AMD Radeon RX 9070.
import http from 'node:http';
import { readFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const extRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

const CHROME_CANDIDATES = [
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
];
const chromePath = CHROME_CANDIDATES.find((p) => existsSync(p));
if (!chromePath) {
  console.error('Chrome or Edge executable not found');
  process.exit(1);
}

const server = http.createServer(async (req, res) => {
  const urlPath = (req.url ?? '/').split('?')[0];
  try {
    if (urlPath === '/' || urlPath === '/index.html') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end('<!doctype html><meta charset="utf-8"><script type="module" src="/gpu_artcnn_test.js"></script>');
      return;
    }
    if (urlPath === '/gpu_artcnn_test.js') {
      const js = await readFile(path.join(extRoot, 'dist-test', 'gpu_artcnn_test.js'));
      res.writeHead(200, { 'Content-Type': 'application/javascript; charset=utf-8' });
      res.end(js);
      return;
    }
    if (urlPath.startsWith('/assets/') && urlPath.endsWith('.bin')) {
      const name = path.basename(urlPath);
      const bin = await readFile(path.join(extRoot, 'assets', name));
      res.writeHead(200, { 'Content-Type': 'application/octet-stream' });
      res.end(bin);
      return;
    }
    if (urlPath === '/favicon.ico') {
      res.writeHead(204);
      res.end();
      return;
    }
    res.writeHead(404);
    res.end('not found');
  } catch (err) {
    res.writeHead(500);
    res.end(String(err));
  }
});

await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
const { port } = server.address();

let browser;
try {
  browser = await puppeteer.launch({
    executablePath: chromePath,
    headless: 'new',
    args: [
      '--enable-unsafe-webgpu',
      '--use-angle=d3d11',
      '--enable-features=Vulkan,UseSkiaRenderer,WebGPUExperimentalFeatures',
      '--ignore-gpu-blocklist',
      '--no-sandbox',
    ],
  });

  const page = await browser.newPage();
  const pageErrors = [];
  page.on('pageerror', (e) => pageErrors.push(e.message));
  page.on('console', (m) => {
    if (m.type() === 'error') pageErrors.push(m.text());
  });

  await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'networkidle0' });
  const results = await page.evaluate(async () => {
    const fn = window.runAllGpuTests;
    if (typeof fn !== 'function') throw new Error('runAllGpuTests missing');
    return await fn();
  });

  console.log('=== LIVE RX 9070 WEBGPU TEST RESULTS ===');
  console.log(JSON.stringify(results, null, 2));
  if (pageErrors.length) {
    console.error('Page/GPU console errors:', pageErrors);
    process.exitCode = 1;
  }
} finally {
  if (browser) await browser.close();
  server.close();
}
