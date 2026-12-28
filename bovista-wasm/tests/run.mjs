// Runs api.js in a browser: node bovista-wasm/tests/run.mjs, after ./build_wasm.sh bovista-wasm/pkg
//
// It needs Chrome, from its usual place or $CHROME, and nothing else. The page sends its results
// here. With --software, Chrome draws without a GPU, as in CI. On Linux, that takes Mesa's
// Vulkan driver (mesa-vulkan-drivers), as Chrome's own may crash.
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

const TIMEOUT = 60_000;
const ROOT = fileURLToPath(new URL('..', import.meta.url));
const TYPES = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html' };
const PAGE = '<!doctype html><canvas id="canvas" width="64" height="64"></canvas><script type="module" src="/tests/api.js"></script>';

const chrome = [
  process.env.CHROME,
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome',
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
].find((path) => path && existsSync(path));
if (!chrome) throw new Error('Chrome is missing: set $CHROME to its path');
if (!existsSync(join(ROOT, 'pkg/bovista.js'))) throw new Error('First run: ./build_wasm.sh bovista-wasm/pkg');

const results = [];
const SOFTWARE = process.platform === 'linux'
  ? ['--enable-features=Vulkan', '--use-angle=vulkan', '--disable-vulkan-surface']
  : ['--use-webgpu-adapter=swiftshader', '--use-gl=angle', '--use-angle=swiftshader'];

let finish;
const finished = new Promise((resolve) => { finish = resolve; });

const server = createServer(async (request, response) => {
  if (request.method === 'POST') {
    let body = '';
    for await (const part of request) body += part;
    response.end();
    const result = JSON.parse(body);
    if (result.isDone) finish();
    else results.push(result);
    return;
  }
  const path = normalize(new URL(request.url, 'http://localhost').pathname);
  try {
    const content = path === '/' ? PAGE : await readFile(join(ROOT, path));
    response.setHeader('Content-Type', TYPES[extname(path) || '.html'] ?? 'text/plain');
    response.end(content);
  } catch {
    response.writeHead(404).end();
  }
});
await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));

const profile = await mkdtemp(join(tmpdir(), 'bovista-'));
const browser = spawn(chrome, [
  '--headless=new', '--no-first-run', `--user-data-dir=${profile}`, '--enable-unsafe-webgpu', '--enable-logging=stderr',
  ...(process.argv.includes('--software') ? SOFTWARE : []),
  `http://localhost:${server.address().port}/`,
], { stdio: ['ignore', 'ignore', 'pipe'] });
let log = '';
browser.stderr.on('data', (data) => { log += data; });
const closed = new Promise((resolve) => browser.once('close', resolve));
closed.then(() => finish('The browser closed too early'));
const timer = setTimeout(() => finish(`It took too long, after: ${results.at(-1)?.name ?? 'nothing'}`), TIMEOUT);

const problem = await finished;
if (problem) results.push({ name: 'it gets to the end', error: problem });
clearTimeout(timer);
browser.kill();
await closed;
server.close();
await rm(profile, { recursive: true, force: true, maxRetries: 5 });

for (const { name, error } of results) console.log(error ? `✗ ${name}\n    ${error}` : `✓ ${name}`);
const failed = results.filter(({ error }) => error).length;
console.log(`${results.length - failed} passed, ${failed} failed`);
if (failed) {
  const errors = log.split('\n').filter((line) => /ERROR|FATAL|gpu_process/.test(line));
  console.log(['', 'What Chrome says:', ...errors.slice(-20)].join('\n'));
}
process.exitCode = failed || !results.length ? 1 : 0;
