/**
 * Opt-in hermetic LIVE two-browser end-to-end test for multi-browser sync.
 *
 * NOT part of the default test suite (`pnpm test`); run explicitly:
 *
 *   cd web && node tests/e2e-local.cjs
 *
 * The test boots a scratch sqlite database, local fake STT and fake
 * OpenAI-compatible LLM endpoints, and the real Scribe server on ephemeral
 * loopback ports. It then drives two real Google Chrome browser contexts
 * (same user, same document) through realtime edit propagation, stale-save
 * conflict handling, dirty-draft preservation (including a second tab), and
 * simultaneous owner-scoped microphone recordings using deterministic
 * frequency-tagged fake audio, and visible worker delay/release while edit
 * leases are held.
 * No deployed service, physical microphone, provider account,
 * or external network access is used.
 *
 * Exit codes: 0 pass, 1 fail, 2 skip/misconfigured. Passwords and API keys
 * are never accepted in argv and are never printed; the scratch password is
 * passed to the CLI only on stdin. Child processes are killed and the scratch
 * directory is removed in finally-style cleanup.
 */
const { chromium } = require('playwright-core');
const fs = require('fs');
const os = require('os');
const net = require('net');
const http = require('http');
const path = require('path');
const crypto = require('crypto');
const { spawn, spawnSync } = require('child_process');

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const WEB_ROOT = path.join(REPO_ROOT, 'web');
const SERVER_ROOT = path.join(REPO_ROOT, 'server');
const CHROME_APP = '/Applications/Google Chrome.app';
const RUN = `${Date.now()}`;
const RUN_TOKEN = Math.random().toString(36).slice(2, 8);
const DOC_TITLE = `E2E-LOCAL-${RUN}`;
const USERNAME = 'e2e-local-user';
const PASSWORD = `e2e-local-${crypto.randomBytes(12).toString('hex')}`;
const BASE_BLOCK = `Исходный блок ${RUN_TOKEN}`;
const BLOCK_MARKER = `BLOCK-A-${RUN_TOKEN}`;
const WINNER_MARKER = `WINNER-A-${RUN_TOKEN}`;
const LOSER_MARKER = `LOSER-B-${RUN_TOKEN}`;
const PCM_SAMPLE_RATE = 16000;
const BROWSER_A_TONE_HZ = 500;
const BROWSER_B_TONE_HZ = 900;
const TONE_SECONDS = 4;
const SILENCE_SECONDS = 16;

const results = [];
function report(step, ok, detail) {
  results.push({ step, ok });
  console.log(`${ok ? 'PASS' : 'FAIL'}: ${step} — ${detail}`);
}

function requireStep(step, ok, detail) {
  report(step, ok, detail);
  if (!ok) {
    throw new Error(`required step failed: ${step}`);
  }
}

function info(step, detail) {
  console.log(`INFO: ${step} — ${detail}`);
}

function skip(reason) {
  console.log(`SKIP: ${reason} (opt-in local live E2E)`);
  process.exit(2);
}

function assertPreflight() {
  if (!fs.existsSync(path.join(CHROME_APP, 'Contents', 'MacOS', 'Google Chrome'))) {
    skip(`Google Chrome is not installed at ${CHROME_APP}`);
  }
  if (!fs.existsSync(path.join(WEB_ROOT, 'node_modules', 'playwright-core'))) {
    skip('playwright-core is not installed in web/node_modules');
  }
}

function newestMtime(entry) {
  const stat = fs.statSync(entry);
  if (!stat.isDirectory()) return stat.mtimeMs;
  let newest = stat.mtimeMs;
  for (const child of fs.readdirSync(entry)) {
    newest = Math.max(newest, newestMtime(path.join(entry, child)));
  }
  return newest;
}

function oldestMtime(entry) {
  const stat = fs.statSync(entry);
  if (!stat.isDirectory()) return stat.mtimeMs;
  let oldest = stat.mtimeMs;
  for (const child of fs.readdirSync(entry)) {
    oldest = Math.min(oldest, oldestMtime(path.join(entry, child)));
  }
  return oldest;
}

function ensureWebBuild() {
  const dist = path.join(WEB_ROOT, 'dist');
  const inputs = [
    path.join(WEB_ROOT, 'src'),
    path.join(WEB_ROOT, 'public'),
    path.join(WEB_ROOT, 'index.html'),
    path.join(WEB_ROOT, 'vite.config.ts'),
    path.join(WEB_ROOT, 'package.json'),
    path.join(WEB_ROOT, 'pnpm-lock.yaml'),
  ].filter((item) => fs.existsSync(item));
  const fresh = fs.existsSync(path.join(dist, 'index.html')) &&
    inputs.every((item) => newestMtime(item) <= oldestMtime(dist));
  if (fresh) {
    info('web-build', 'reusing fresh web/dist');
    return;
  }
  info('web-build', 'web/dist is stale or missing; running pnpm build');
  const built = spawnSync('pnpm', ['build'], {
    cwd: WEB_ROOT,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    env: { ...process.env },
  });
  if (built.status !== 0) {
    console.error('FATAL: pnpm build failed');
    process.stdout.write((built.stdout || '').slice(-3000));
    process.stderr.write((built.stderr || '').slice(-3000));
    process.exit(2);
  }
}

function getFreePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.unref();
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const address = server.address();
      const port = address && typeof address === 'object' ? address.port : 0;
      server.close(() => resolve(port));
    });
  });
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on('data', (chunk) => chunks.push(chunk));
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

function jsonResponse(res, status, payload) {
  const body = Buffer.from(JSON.stringify(payload), 'utf8');
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': body.length,
  });
  res.end(body);
}

function createToneWavBase64(frequencyHz) {
  const toneSamples = TONE_SECONDS * PCM_SAMPLE_RATE;
  const totalSamples = (TONE_SECONDS + SILENCE_SECONDS) * PCM_SAMPLE_RATE;
  const pcm = Buffer.alloc(totalSamples * 2);
  const fadeSamples = Math.floor(PCM_SAMPLE_RATE * 0.02);
  const amplitude = 11000;
  for (let i = 0; i < toneSamples; i++) {
    const envelope = Math.min(1, i / fadeSamples, (toneSamples - i) / fadeSamples);
    const sample = Math.round(
      Math.sin((2 * Math.PI * frequencyHz * i) / PCM_SAMPLE_RATE) * amplitude * envelope,
    );
    pcm.writeInt16LE(sample, i * 2);
  }

  const header = Buffer.alloc(44);
  const dataBytes = pcm.length;
  header.write('RIFF', 0, 'ascii');
  header.writeUInt32LE(36 + dataBytes, 4);
  header.write('WAVE', 8, 'ascii');
  header.write('fmt ', 12, 'ascii');
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22);
  header.writeUInt32LE(PCM_SAMPLE_RATE, 24);
  header.writeUInt32LE(PCM_SAMPLE_RATE * 2, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write('data', 36, 'ascii');
  header.writeUInt32LE(dataBytes, 40);
  return Buffer.concat([header, pcm]).toString('base64');
}

function goertzelPower(samples, frequencyHz) {
  const omega = (2 * Math.PI * frequencyHz) / PCM_SAMPLE_RATE;
  const coefficient = 2 * Math.cos(omega);
  let q0 = 0;
  let q1 = 0;
  let q2 = 0;
  for (let i = 0; i < samples.length; i++) {
    q0 = samples[i] + coefficient * q1 - q2;
    q2 = q1;
    q1 = q0;
  }
  return q1 * q1 + q2 * q2 - coefficient * q1 * q2;
}

function analyzeStreamTone(raw) {
  const sampleCount = Math.floor(raw.length / 2);
  if (sampleCount < PCM_SAMPLE_RATE / 2) {
    return { tone: 'unknown', ratio: 0, meanSquare: 0 };
  }
  const samples = new Float64Array(sampleCount);
  let sumSquares = 0;
  for (let i = 0; i < sampleCount; i++) {
    const sample = raw.readInt16LE(i * 2) / 32768;
    samples[i] = sample;
    sumSquares += sample * sample;
  }
  const meanSquare = sumSquares / sampleCount;
  const powerA = goertzelPower(samples, BROWSER_A_TONE_HZ);
  const powerB = goertzelPower(samples, BROWSER_B_TONE_HZ);
  const aDominates = powerA >= powerB;
  const stronger = aDominates ? powerA : powerB;
  const weaker = aDominates ? powerB : powerA;
  const ratio = weaker === 0 ? Number.POSITIVE_INFINITY : stronger / weaker;
  const tone = meanSquare > 0.005 && ratio >= 10
    ? (aDominates ? 'browser-a-500hz' : 'browser-b-900hz')
    : 'unknown';
  return { tone, ratio, meanSquare };
}

function createFakeSttServer() {
  const state = {
    streamCount: 0,
    batchCount: 0,
    probeCount: 0,
    transcripts: [],
    streams: [],
  };
  const server = http.createServer(async (req, res) => {
    try {
      const url = new URL(req.url || '/', 'http://127.0.0.1');
      if (req.method === 'GET' && url.pathname.endsWith('/audio/transcriptions/stream')) {
        state.probeCount += 1;
        jsonResponse(res, 405, { error: 'method_not_allowed' });
        return;
      }
      if (req.method === 'POST' && url.pathname.endsWith('/audio/transcriptions/stream')) {
        // The scribe STT client opens one streaming HTTP POST per speech segment
        // as soon as VAD detects speech. Register the request before consuming
        // the body so this count proves stream ingestion startup, not merely
        // eventual transcription completion.
        const stream = {
          id: state.streams.length + 1,
          openedAt: Date.now(),
          bytes: 0,
          tone: 'pending',
          toneRatio: 0,
          meanSquare: 0,
          transcript: '',
          completed: false,
        };
        state.streams.push(stream);
        state.streamCount += 1;
        const raw = await readBody(req);
        const analysis = analyzeStreamTone(raw);
        stream.bytes = raw.length;
        stream.tone = analysis.tone;
        stream.toneRatio = analysis.ratio;
        stream.meanSquare = analysis.meanSquare;
        const text = `фрагмент-${stream.id}-${stream.tone}-${RUN_TOKEN}`;
        stream.transcript = text;
        stream.completed = true;
        state.transcripts.push(text);
        jsonResponse(res, 200, { text });
        return;
      }
      if (req.method === 'POST' && url.pathname.endsWith('/audio/transcriptions')) {
        await readBody(req);
        state.batchCount += 1;
        const text = `batch-фрагмент-${state.batchCount}-${RUN_TOKEN}`;
        state.transcripts.push(text);
        jsonResponse(res, 200, { text });
        return;
      }
      jsonResponse(res, 404, { error: 'not_found' });
    } catch {
      jsonResponse(res, 500, { error: 'fake_stt_error' });
    }
  });
  return { server, state };
}

function operationsForReplica(replica) {
  if (!replica || replica === 'Учёт ручной правки') {
    return [{ op: 'noop' }];
  }
  return [{
    op: 'append',
    md: `### Голосовой фрагмент\n\n${replica}`,
  }];
}

function createFakeLlmServer() {
  const state = { requests: 0, replicas: [] };
  const server = http.createServer(async (req, res) => {
    try {
      const url = new URL(req.url || '/', 'http://127.0.0.1');
      if (req.method !== 'POST' || !url.pathname.endsWith('/chat/completions')) {
        jsonResponse(res, 404, { error: 'not_found' });
        return;
      }
      const raw = await readBody(req);
      state.requests += 1;
      let payload;
      try {
        payload = JSON.parse(raw.toString('utf8'));
      } catch {
        jsonResponse(res, 400, { error: { message: 'invalid json', code: 'invalid_json' } });
        return;
      }
      let replica = '';
      try {
        const userMessage = (payload.messages || []).find((item) => item && item.role === 'user');
        const userPayload = JSON.parse(userMessage && userMessage.content ? userMessage.content : '{}');
        replica = typeof userPayload.replica === 'string' ? userPayload.replica : '';
      } catch {
        replica = '';
      }
      state.replicas.push(replica);
      const reply = {
        understanding: replica ? 'Записываю голосовую реплику.' : 'Нет изменений.',
        operations: operationsForReplica(replica),
      };
      jsonResponse(res, 200, {
        id: `chatcmpl-e2e-${state.requests}`,
        object: 'chat.completion',
        created: Math.floor(Date.now() / 1000),
        model: payload.model || 'fake-e2e-model',
        choices: [{
          index: 0,
          message: { role: 'assistant', content: JSON.stringify(reply) },
          finish_reason: 'stop',
        }],
      });
    } catch {
      jsonResponse(res, 500, { error: { message: 'fake llm error', code: 'fake_llm_error' } });
    }
  });
  return { server, state };
}

function listen(server) {
  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const address = server.address();
      resolve(address && typeof address === 'object' ? address.port : 0);
    });
  });
}

function closeHttpServer(server) {
  return new Promise((resolve) => {
    if (!server.listening) {
      resolve();
      return;
    }
    server.close(() => resolve());
    if (typeof server.closeAllConnections === 'function') server.closeAllConnections();
    if (typeof server.closeIdleConnections === 'function') server.closeIdleConnections();
  });
}

function runSyncChecked(command, args, options, label, input) {
  const result = spawnSync(command, args, {
    ...options,
    input,
    encoding: 'utf8',
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  if (result.error || result.status !== 0) {
    const stdout = (result.stdout || '').slice(-1200);
    const stderr = (result.stderr || '').slice(-1200);
    throw new Error(`${label} failed status=${result.status} error=${result.error ? String(result.error) : 'none'} stdout=${stdout} stderr=${stderr}`);
  }
  return result;
}

function spawnLogged(command, args, options, logBase) {
  const stdoutPath = `${logBase}.stdout.log`;
  const stderrPath = `${logBase}.stderr.log`;
  const stdoutFd = fs.openSync(stdoutPath, 'a');
  const stderrFd = fs.openSync(stderrPath, 'a');
  const child = spawn(command, args, {
    ...options,
    stdio: ['ignore', stdoutFd, stderrFd],
  });
  fs.closeSync(stdoutFd);
  fs.closeSync(stderrFd);
  return { child, stdoutPath, stderrPath };
}

function waitForExit(child) {
  return new Promise((resolve) => {
    if (child.exitCode !== null || child.signalCode !== null) {
      resolve(true);
      return;
    }
    child.once('exit', () => resolve(true));
  });
}

async function stopChild(entry) {
  if (!entry || !entry.child || entry.child.exitCode !== null || entry.child.signalCode !== null) return;
  entry.child.kill('SIGTERM');
  const exited = await Promise.race([
    waitForExit(entry.child),
    new Promise((resolve) => setTimeout(() => resolve(false), 3500)),
  ]);
  if (!exited && entry.child.exitCode === null && entry.child.signalCode === null) {
    entry.child.kill('SIGKILL');
    await waitForExit(entry.child);
  }
}

function tailFile(file) {
  try {
    return fs.readFileSync(file, 'utf8').slice(-1800).replace(/\s+/g, ' ').trim();
  } catch {
    return '';
  }
}

async function waitForServer(baseUrl, serverEntry, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  let last = 'no response';
  while (Date.now() < deadline) {
    try {
      const response = await fetch(`${baseUrl}/api/healthz`);
      last = `status=${response.status}`;
      if (response.status === 200) return;
    } catch (err) {
      last = String(err).slice(0, 120);
    }
    if (serverEntry.child.exitCode !== null) {
      throw new Error(`scribe server exited early code=${serverEntry.child.exitCode}; stderr=${tailFile(serverEntry.stderrPath)}`);
    }
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  throw new Error(`scribe server health timeout (${last}); stderr=${tailFile(serverEntry.stderrPath)}`);
}

async function addFakeMicrophone(context, wavB64) {
  await context.addInitScript(({ b64 }) => {
    const original = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = async (constraints) => {
      if (!constraints || !constraints.audio) return original(constraints);
      if (
        window.__fakeStream &&
        window.__fakeStream.getAudioTracks().some((track) => track.readyState === 'live')
      ) {
        return window.__fakeStream;
      }
      const audioContext = new AudioContext();
      const binary = atob(b64);
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
      const audio = await audioContext.decodeAudioData(bytes.buffer);
      const source = audioContext.createBufferSource();
      source.buffer = audio;
      source.loop = true;
      const destination = audioContext.createMediaStreamDestination();
      source.connect(destination);
      source.start();
      window.__fakeStream = destination.stream;
      return destination.stream;
    };
  }, { b64: wavB64 });
}

async function login(page, baseUrl) {
  await page.goto(`${baseUrl}/`, { waitUntil: 'domcontentloaded', timeout: 15000 });
  await page.waitForSelector('.login-form input[type="password"]', { timeout: 10000 });
  await page.fill('.login-form input[type="text"]', USERNAME);
  await page.fill('.login-form input[type="password"]', PASSWORD);
  await page.click('.login-form button:has-text("Войти")');
  await page.waitForSelector('main.workspace', { timeout: 12000 });
}

async function createAndTitleDocument(page, title) {
  await page.click('button[aria-label="Новый документ"]');
  await page.waitForSelector('.title-editor__display', { timeout: 8000 });
  await page.click('.title-editor__display');
  await page.fill('.title-editor__input', title);
  await page.press('.title-editor__input', 'Enter');
  await page.waitForFunction(
    (expected) => document.querySelector('.title-editor__display')?.textContent === expected,
    title,
    { timeout: 8000 },
  );
  const docId = await page.evaluate(async (expectedTitle) => {
    const response = await fetch('/api/documents', { headers: { 'X-Scribe': '1' } });
    const docs = await response.json();
    const mine = docs.find((doc) => (doc.title || '') === expectedTitle);
    return mine ? mine.id : null;
  }, title);
  if (!docId) throw new Error('created document was not found in the document list API');
  return docId;
}

async function openDocument(page, title) {
  await page.click('button[aria-label^="Документы"]');
  await page.waitForSelector('.doc-list', { timeout: 8000 });
  await page.click(`.doc-list__open:has-text("${title}")`);
  await page.waitForFunction(
    (expected) => document.querySelector('.title-editor__display')?.textContent === expected,
    title,
    { timeout: 10000 },
  );
}

async function seedDocumentContent(page, docId, markdown) {
  const result = await page.evaluate(async ({ id, md }) => {
    const headers = { 'X-Scribe': '1', 'Content-Type': 'application/json' };
    const beforeResponse = await fetch(`/api/documents/${id}`, { headers: { 'X-Scribe': '1' } });
    const before = await beforeResponse.json();
    const put = await fetch(`/api/documents/${id}/content`, {
      method: 'PUT',
      headers,
      body: JSON.stringify({ markdown: md, base_version_id: before.head_version_id }),
    });
    return { getStatus: beforeResponse.status, putStatus: put.status, body: put.ok ? await put.json() : await put.text() };
  }, { id: docId, md: markdown });
  if (result.getStatus !== 200 || result.putStatus !== 200) {
    throw new Error(`seed content failed get=${result.getStatus} put=${result.putStatus}`);
  }
}

async function waitExportContains(page, docId, marker, timeout = 10000) {
  await page.waitForFunction(async ({ id, expected }) => {
    const response = await fetch(`/api/documents/${id}/export`, { headers: { 'X-Scribe': '1' } });
    if (!response.ok) return false;
    return (await response.text()).includes(expected);
  }, { id: docId, expected: marker }, { timeout });
}

async function waitDomContains(page, selector, marker, timeout = 10000) {
  await page.waitForFunction(({ sel, expected }) => {
    const element = document.querySelector(sel);
    return !!element && (element.textContent || '').includes(expected);
  }, { sel: selector, expected: marker }, { timeout });
}

async function documentState(page, docId) {
  return page.evaluate(async (id) => {
    const response = await fetch(`/api/documents/${id}`, { headers: { 'X-Scribe': '1' } });
    if (!response.ok) return { status: response.status, utterances: [], head_version_id: null };
    const detail = await response.json();
    return {
      status: response.status,
      head_version_id: detail.head_version_id,
      versions: (detail.versions || []).length,
      utterances: (detail.utterances || []).map((item) => ({
        id: item.id,
        seq: item.seq,
        kind: item.kind,
        status: item.status,
        text: item.text || '',
        error_code: item.error_code || null,
        error_detail: item.error_detail || null,
        version_id: item.version_id,
      })),
    };
  }, docId);
}

async function waitForManualTriggersSettled(page, docId, timeout = 10000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    const detail = await documentState(page, docId);
    const triggers = detail.utterances.filter((item) => item.kind === 'manual_trigger');
    if (triggers.every((item) => ['noop', 'applied', 'failed'].includes(item.status))) return;
    await page.waitForTimeout(250);
  }
  throw new Error('manual trigger rows did not settle');
}

async function exportText(page, docId) {
  return page.evaluate(async (id) => {
    const response = await fetch(`/api/documents/${id}/export`, { headers: { 'X-Scribe': '1' } });
    return response.ok ? await response.text() : '';
  }, docId);
}

async function cmText(page) {
  const locator = page.locator('.doc-raw .cm-content').first();
  return await locator.innerText();
}

async function recordStateLabel(page) {
  const element = await page.$('.record-controls__state');
  return element ? (await element.textContent() || '').trim() : '';
}

async function waitSpeechUtterances(page, docId, count, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  let last = [];
  while (Date.now() < deadline) {
    const detail = await documentState(page, docId);
    last = detail.utterances.filter((item) => item.kind === 'speech' && item.status === 'applied' && item.text);
    if (last.length >= count) return last;
    await page.waitForTimeout(500);
  }
  throw new Error(`timed out waiting for ${count} applied speech utterances; saw ${JSON.stringify(last)}`);
}

async function waitNewSpeechUtterance(page, docId, beforeIds, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  let seen = [];
  while (Date.now() < deadline) {
    const detail = await documentState(page, docId);
    seen = detail.utterances.filter((item) => item.kind === 'speech' && !beforeIds.includes(item.id));
    if (seen.length >= 1) return seen[0];
    await page.waitForTimeout(250);
  }
  throw new Error(`timed out waiting for a new speech utterance; saw ${JSON.stringify(seen)}`);
}

async function waitUtteranceStatus(page, docId, utteranceId, status, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  let row = null;
  while (Date.now() < deadline) {
    const detail = await documentState(page, docId);
    row = detail.utterances.find((item) => item.id === utteranceId) || null;
    if (row && row.status === status) return row;
    await page.waitForTimeout(250);
  }
  throw new Error(`timed out waiting for utterance ${utteranceId} status ${status}; saw ${JSON.stringify(row)}`);
}

async function replicaTexts(page) {
  return page.evaluate(() => Array.from(document.querySelectorAll('.replica-item__text')).map((el) => el.textContent || ''));
}

async function run() {
  assertPreflight();
  ensureWebBuild();

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'scribe-e2e-local-'));
  const children = [];
  const servers = [];
  let browser = null;
  let docId = null;
  let pageA = null;
  let exitCode = 1;

  try {
    const stt = createFakeSttServer();
    const llm = createFakeLlmServer();
    servers.push(stt.server, llm.server);
    const sttPort = await listen(stt.server);
    const llmPort = await listen(llm.server);
    const scribePort = await getFreePort();
    const dbPath = path.join(tmpDir, 'e2e.db');
    const databaseUrl = `sqlite+aiosqlite:///${dbPath}`;
    const baseUrl = `http://127.0.0.1:${scribePort}`;
    const childEnv = {
      ...process.env,
      SCRIBE_DATABASE_URL: databaseUrl,
      SCRIBE_HOST: '127.0.0.1',
      SCRIBE_PORT: String(scribePort),
      SCRIBE_STT_BASE_URL: `http://127.0.0.1:${sttPort}`,
      SCRIBE_LLM_BASE_URL: `http://127.0.0.1:${llmPort}`,
      SCRIBE_LLM_API_KEY: 'fake-e2e-llm-key',
      SCRIBE_COOKIE_SECURE: 'never',
      SCRIBE_ALLOWED_HOSTS: '127.0.0.1,localhost,::1',
      PYTHONUNBUFFERED: '1',
    };

    runSyncChecked('uv', ['run', 'alembic', 'upgrade', 'head'], {
      cwd: SERVER_ROOT,
      env: childEnv,
    }, 'scratch database migration');
    runSyncChecked('uv', ['run', 'python', '-m', 'scribe.cli', 'user', 'add', USERNAME, '--password-stdin'], {
      cwd: SERVER_ROOT,
      env: childEnv,
    }, 'scratch user creation', `${PASSWORD}\n`);

    const serverEntry = spawnLogged('uv', ['run', 'python', '-m', 'scribe.cli'], {
      cwd: SERVER_ROOT,
      env: childEnv,
    }, path.join(tmpDir, 'scribe-server'));
    children.push(serverEntry);
    await waitForServer(baseUrl, serverEntry);
    requireStep('infrastructure-boots', true, `scribe=${scribePort} stt=${sttPort} llm=${llmPort}`);

    const browserAWavB64 = createToneWavBase64(BROWSER_A_TONE_HZ);
    const browserBWavB64 = createToneWavBase64(BROWSER_B_TONE_HZ);
    browser = await chromium.launch({
      channel: 'chrome',
      headless: true,
      args: ['--autoplay-policy=no-user-gesture-required'],
    });
    const contextA = await browser.newContext({ permissions: ['microphone'] });
    const contextB = await browser.newContext({ permissions: ['microphone'] });
    await addFakeMicrophone(contextA, browserAWavB64);
    await addFakeMicrophone(contextB, browserBWavB64);
    pageA = await contextA.newPage();
    const pageB = await contextB.newPage();
    for (const page of [pageA, pageB]) page.setDefaultTimeout(12000);

    await login(pageA, baseUrl);
    await login(pageB, baseUrl);
    const secure = await pageA.evaluate(() => ({
      secure: window.isSecureContext,
      media: !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia),
      user: document.querySelector('.app-user')?.textContent || '',
    }));
    requireStep('two-browser-login-secure-context', secure.secure && secure.media && secure.user === USERNAME,
      JSON.stringify(secure));

    docId = await createAndTitleDocument(pageA, DOC_TITLE);
    requireStep('document-created-in-browser-a', docId > 0, `docId=${docId}`);
    const seedMarkdown = `# E2E ${RUN_TOKEN}\n\n${BASE_BLOCK}\n`;
    await seedDocumentContent(pageA, docId, seedMarkdown);
    await waitExportContains(pageA, docId, BASE_BLOCK);
    await waitForManualTriggersSettled(pageA, docId);

    await openDocument(pageB, DOC_TITLE);
    const pageB2 = await contextB.newPage();
    pageB2.setDefaultTimeout(12000);
    await pageB2.goto(`${baseUrl}/`, { waitUntil: 'domcontentloaded', timeout: 15000 });
    await pageB2.waitForSelector('main.workspace', { timeout: 12000 });
    await openDocument(pageB2, DOC_TITLE);
    await waitDomContains(pageA, '.doc-interpreted', BASE_BLOCK);
    await waitDomContains(pageB, '.doc-interpreted', BASE_BLOCK);
    await waitDomContains(pageB2, '.doc-interpreted', BASE_BLOCK);
    requireStep('same-document-open-in-two-contexts-and-second-tab', true,
      `docId=${docId} contexts=A,B tabB2=open`);

    // (a) Realtime propagation of an interpreted-mode manual block edit.
    await pageA.click(`.doc-block:has-text("${BASE_BLOCK}")`);
    await pageA.waitForSelector('.doc-block-editor .cm-content', { timeout: 8000 });
    await pageA.fill('.doc-block-editor .cm-content', `Блок изменён ${BLOCK_MARKER}`);
    await pageA.click('.doc-block-editor__actions button:has-text("Сохранить")');
    await waitExportContains(pageA, docId, BLOCK_MARKER);
    await waitDomContains(pageB, '.doc-interpreted', BLOCK_MARKER, 10000);
    requireStep('a-realtime-manual-block-edit-propagates-to-browser-b', true,
      `marker=${BLOCK_MARKER}`);

    // (b/c/d) Both raw editors start from the same base. B stays dirty while
    // A commits; B's stale save then takes the server conflict path. The
    // second tab in B's browser context is clean and must resync normally.
    await pageA.click('button[aria-label="Исходный markdown"]');
    await pageB.click('button[aria-label="Исходный markdown"]');
    await pageA.waitForSelector('.doc-raw .cm-content', { timeout: 8000 });
    await pageB.waitForSelector('.doc-raw .cm-content', { timeout: 8000 });
    await waitDomContains(pageA, '.doc-raw .cm-content', BLOCK_MARKER);
    await waitDomContains(pageB, '.doc-raw .cm-content', BLOCK_MARKER);
    const winnerMarkdown = `# E2E ${RUN_TOKEN}\n\nБлок изменён ${BLOCK_MARKER}\n\n${WINNER_MARKER}\n`;
    const loserMarkdown = `# E2E ${RUN_TOKEN}\n\nБлок изменён ${BLOCK_MARKER}\n\n${LOSER_MARKER}\n`;
    await pageA.fill('.doc-raw .cm-content', winnerMarkdown);
    await pageB.fill('.doc-raw .cm-content', loserMarkdown);
    await pageA.click('.doc-raw__actions button:has-text("Сохранить")');
    await waitExportContains(pageA, docId, WINNER_MARKER);
    await pageB.waitForTimeout(1200);
    const dirtyAfterRemote = await cmText(pageB);
    const dirtyIndicator = await pageB.locator('.doc-raw__actions').innerText();
    requireStep('c-dirty-draft-in-browser-b-survives-remote-commit',
      dirtyAfterRemote.includes(LOSER_MARKER) && !dirtyAfterRemote.includes(WINNER_MARKER) && dirtyIndicator.includes('Есть несохранённые изменения'),
      `dirtyContainsLoser=${dirtyAfterRemote.includes(LOSER_MARKER)} winnerLeaked=${dirtyAfterRemote.includes(WINNER_MARKER)}`);

    await waitDomContains(pageB2, '.doc-interpreted', WINNER_MARKER, 10000);
    requireStep('d-second-tab-same-browser-context-resyncs-remote-commit', true,
      'clean tab B2 shows winner while dirty tab B1 keeps its draft');

    await pageB.click('.doc-raw__actions button:has-text("Сохранить")');
    await pageB.waitForSelector('.conflict-banner', { timeout: 8000 });
    const conflictItems = pageB.locator('.replica-item').filter({ hasText: 'Ручное редактирование не применено' });
    await conflictItems.first().waitFor({ timeout: 8000 });
    const conflictCount = await conflictItems.count();
    const retryCount = await conflictItems.first().locator('.replica-item__retry').count();
    const conflictBadgeCount = await conflictItems.first().locator('text=⚠ конфликт').count();
    requireStep('b-stale-save-produces-conflict-badge-without-retry',
      conflictCount >= 1 && retryCount === 0 && conflictBadgeCount >= 1,
      `conflictRows=${conflictCount} retryControls=${retryCount} badges=${conflictBadgeCount}`);
    const finalConflictExport = await exportText(pageA, docId);
    requireStep('b-document-content-remains-winner-after-loser-save',
      finalConflictExport.includes(WINNER_MARKER) && !finalConflictExport.includes(LOSER_MARKER),
      `winner=${finalConflictExport.includes(WINNER_MARKER)} loser=${finalConflictExport.includes(LOSER_MARKER)}`);

    // (f) The raw editors above hold continuously heartbeated edit leases.
    // Start and pause one recording while those leases are open: transcription
    // reaches a durable speech row, but the worker must not apply it. Closing
    // the editors releases the leases and the same row is then applied.
    const speechBeforeLease = (await documentState(pageA, docId)).utterances
      .filter((item) => item.kind === 'speech')
      .map((item) => item.id);
    await pageB.click('button[aria-label="Начать запись"]');
    await pageB.waitForFunction(() => (document.querySelector('.record-controls__state')?.textContent || '').includes('Идёт запись'), null, { timeout: 12000 });
    await pageB.waitForTimeout(3500);
    await pageB.click('button[aria-label="Приостановить запись"]');
    await pageB.waitForFunction(() => (document.querySelector('.record-controls__state')?.textContent || '').startsWith('Пауза'), null, { timeout: 8000 });
    const leaseSpeech = await waitNewSpeechUtterance(pageA, docId, speechBeforeLease, 10000);
    await pageA.waitForTimeout(1500);
    const duringLeaseState = await documentState(pageA, docId);
    const duringLeaseRow = duringLeaseState.utterances.find((item) => item.id === leaseSpeech.id);
    const exportDuringLease = await exportText(pageA, docId);
    requireStep('f-open-edit-lease-visibly-delays-worker-application',
      !!duringLeaseRow && duringLeaseRow.status !== 'applied' && !duringLeaseRow.version_id && !exportDuringLease.includes(leaseSpeech.text),
      `status=${duringLeaseRow ? duringLeaseRow.status : 'missing'} versionId=${duringLeaseRow ? duringLeaseRow.version_id : null}`);

    await pageA.click('button[aria-label="Интерпретированный"]');
    await pageB.click('button[aria-label="Интерпретированный"]');
    await waitDomContains(pageA, '.doc-interpreted', WINNER_MARKER);
    const leaseApplied = await waitUtteranceStatus(pageA, docId, leaseSpeech.id, 'applied', 10000);
    const exportAfterLease = await exportText(pageA, docId);
    requireStep('f-edit-lease-release-allows-worker-application',
      leaseApplied.version_id !== null && exportAfterLease.includes(leaseSpeech.text),
      `status=${leaseApplied.status} versionId=${leaseApplied.version_id}`);
    await waitForManualTriggersSettled(pageA, docId);
    const leaseStop = await pageB.$('button:has-text("Стоп")');
    if (leaseStop) {
      await leaseStop.click();
      await pageB.waitForFunction(() => (document.querySelector('.record-controls__state')?.textContent || '') === 'Запись не идёт', null, { timeout: 8000 });
    }

    // (e) Simultaneous owner-scoped recordings in the two browser contexts.
    const streamsBeforeSimultaneous = stt.state.streams.length;
    const speechBeforeSimultaneous = (await documentState(pageA, docId)).utterances
      .filter((item) => item.kind === 'speech' && item.status === 'applied')
      .map((item) => item.id);
    await pageA.click('button[aria-label="Начать запись"]');
    await pageB.click('button[aria-label="Начать запись"]');
    await pageA.waitForFunction(() => (document.querySelector('.record-controls__state')?.textContent || '').includes('Идёт запись (и в других окнах)'), null, { timeout: 12000 });
    await pageB.waitForFunction(() => (document.querySelector('.record-controls__state')?.textContent || '').includes('Идёт запись (и в других окнах)'), null, { timeout: 12000 });
    const stateAAfterStart = await recordStateLabel(pageA);
    const stateBAfterStart = await recordStateLabel(pageB);
    const busyVisible = await pageB.locator('.record-controls__error').count();
    requireStep('e-simultaneous-recordings-start-as-distinct-sessions',
      stateAAfterStart.includes('Идёт запись') && stateBAfterStart.includes('Идёт запись') && busyVisible === 0,
      `A="${stateAAfterStart}" B="${stateBAfterStart}" busyErrors=${busyVisible}`);

    await pageA.waitForTimeout(3500);
    await pageA.click('button[aria-label="Приостановить запись"]');
    await pageA.waitForFunction(() => (document.querySelector('.record-controls__state')?.textContent || '').startsWith('Пауза'), null, { timeout: 8000 });
    await pageB.waitForTimeout(600);
    const stateAPaused = await recordStateLabel(pageA);
    const stateBWhileAPaused = await recordStateLabel(pageB);
    requireStep('e-pause-in-a-does-not-pause-browser-b',
      stateAPaused.startsWith('Пауза') && stateBWhileAPaused.includes('Идёт запись'),
      `A="${stateAPaused}" B="${stateBWhileAPaused}"`);

    // A's explicit pause finalizes its own utterance early. B continues into
    // the silence portion of its deterministic loop, producing the second row.
    // The fake STT request fingerprints then prove that the two rows came from
    // one ingestion stream carrying browser A's 500 Hz audio and one carrying
    // browser B's 900 Hz audio, not from two segments of a single capture.
    const firstApplied = await waitSpeechUtterances(
      pageA, docId, speechBeforeSimultaneous.length + 1, 12000,
    );
    const firstNewApplied = firstApplied.filter((item) => !speechBeforeSimultaneous.includes(item.id));
    requireStep('e-browser-a-paused-session-produces-utterance', firstNewApplied.length >= 1,
      `text=${JSON.stringify((firstNewApplied[0] || {}).text || '').slice(0, 100)}`);
    const bothApplied = await waitSpeechUtterances(
      pageA, docId, speechBeforeSimultaneous.length + 2, 35000,
    );
    const simultaneousApplied = bothApplied.filter((item) => !speechBeforeSimultaneous.includes(item.id));
    const speechTexts = simultaneousApplied.map((item) => item.text);
    const simultaneousStreams = stt.state.streams.slice(streamsBeforeSimultaneous);
    const aStreams = simultaneousStreams.filter((item) => item.completed && item.tone === 'browser-a-500hz');
    const bStreams = simultaneousStreams.filter((item) => item.completed && item.tone === 'browser-b-900hz');
    const streamTranscripts = [aStreams[0] && aStreams[0].transcript, bStreams[0] && bStreams[0].transcript];
    const rowsMatchFingerprintedStreams = streamTranscripts.every((text) => text && speechTexts.includes(text));
    const streamDetails = simultaneousStreams.map((item) => {
      const ratio = item.toneRatio === Number.POSITIVE_INFINITY ? 'inf' : item.toneRatio.toFixed(1);
      return `${item.id}:${item.tone}:r${ratio}`;
    }).join(',');
    requireStep('e-both-recordings-produce-distinct-applied-utterances',
      simultaneousStreams.length === 2 &&
      aStreams.length === 1 &&
      bStreams.length === 1 &&
      simultaneousApplied.length === 2 &&
      rowsMatchFingerprintedStreams,
      `streams=${simultaneousStreams.length} rows=${simultaneousApplied.length} matched=${rowsMatchFingerprintedStreams} ${streamDetails}`);

    const replicasA = await replicaTexts(pageA);
    const replicasB = await replicaTexts(pageB);
    const visibleInBoth = speechTexts.every((text) => replicasA.includes(text) && replicasB.includes(text));
    requireStep('e-utterances-appear-in-both-browsers-without-reload', visibleInBoth,
      `visibleInBoth=${visibleInBoth}`);
    const recordingExport = await exportText(pageA, docId);
    const exportHasSpeech = speechTexts.every((text) => recordingExport.includes(text));
    requireStep('e-worker-commits-transcriptions-to-shared-document', exportHasSpeech,
      `exportHasSpeech=${exportHasSpeech}`);

    for (const page of [pageA, pageB]) {
      const stop = await page.$('button:has-text("Стоп")');
      if (stop) await stop.click().catch(() => {});
    }

    // Delete only the exact document this run created. The scratch database is
    // removed with the temp directory regardless, but this verifies ordinary
    // owner cleanup through the live API.
    const deleteStatus = await pageA.evaluate(async (id) => {
      const response = await fetch(`/api/documents/${id}`, { method: 'DELETE', headers: { 'X-Scribe': '1' } });
      return response.status;
    }, docId);
    report('own-document-cleanup', deleteStatus === 204, `deleteStatus=${deleteStatus}`);

    info('lease-worker-observability',
      'live lease blocking and release were verified; server integration additionally pins seq-ordered worker completion');
    info('fake-services', `stt streams=${stt.state.streamCount} probes=${stt.state.probeCount}; llm requests=${llm.state.requests}`);
    exitCode = results.some((item) => !item.ok) ? 1 : 0;
  } catch (err) {
    console.error(`FAIL: fatal-e2e-error — ${String(err && err.message ? err.message : err).slice(0, 1000)}`);
    exitCode = 1;
  } finally {
    if (browser) {
      await browser.close().catch(() => {});
    }
    for (const entry of children.reverse()) {
      await stopChild(entry);
    }
    for (const server of servers.reverse()) {
      await closeHttpServer(server);
    }
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }

  const passed = results.filter((item) => item.ok).length;
  const failed = results.length - passed;
  console.log(`SUMMARY: ${passed}/${results.length} passed (${failed} failed)`);
  console.log('EXACT-RUN-COMMAND: cd web && node tests/e2e-local.cjs');
  process.exit(exitCode);
}

run().catch((err) => {
  console.error(`FATAL ${String(err).slice(0, 500)}`);
  process.exit(2);
});
