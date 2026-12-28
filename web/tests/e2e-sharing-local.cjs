/**
 * Opt-in hermetic multi-user sharing browser E2E test.
 *
 * NOT part of the default test suite (`pnpm test`); run explicitly:
 *
 *   cd web && node tests/e2e-sharing-local.cjs
 *
 * The harness boots a scratch migrated SQLite database, fake loopback STT and
 * OpenAI-compatible LLM endpoints, and the real Scribe server/static web build
 * on ephemeral loopback ports. It drives one headless system Chrome browser
 * with three isolated contexts (owner, viewer, editor) through the approved
 * sharing lifecycle. No external provider, physical microphone, deployed
 * service, or browser download is used.
 *
 * Exit codes: 0 pass, 1 product/harness assertion failure, 2 missing or
 * misconfigured local infrastructure. Random passwords are passed to the CLI
 * only on stdin and are never printed; cookies/tokens/provider keys and
 * sensitive response bodies are never printed.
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
const RUN_TOKEN = Math.random().toString(36).slice(2, 8).replace(/[^a-z0-9]/g, 'x');
const DOC_TITLE = `E2E-SHARE-${RUN_TOKEN}`;
const COPY_TITLE = `${DOC_TITLE} (копия)`;
const BASE_BLOCK = `Исходный общий блок ${RUN_TOKEN}`;
const EDITOR_MARKER = `Правка-редактора-${RUN_TOKEN}`;
const VIEWER_MUTATION_MARKER = `viewer-mutation-${RUN_TOKEN}`;
const INNER_FOLDER = `inbox-${RUN_TOKEN}`;
const REALTIME_DOWNGRADE_TIMEOUT_MS = 10000;
const WS_REVALIDATION_BOUND_MS = 5000;
const REVOKE_TERMINAL_TIMEOUT_MS = WS_REVALIDATION_BOUND_MS + 7000;
const USERS = {
  owner: {
    username: `e2e-o-${RUN_TOKEN}`,
    password: `pw-${crypto.randomBytes(16).toString('hex')}`,
  },
  viewer: {
    username: `e2e-v-${RUN_TOKEN}`,
    password: `pw-${crypto.randomBytes(16).toString('hex')}`,
  },
  editor: {
    username: `e2e-e-${RUN_TOKEN}`,
    password: `pw-${crypto.randomBytes(16).toString('hex')}`,
  },
};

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
  console.log(`SKIP: ${reason} (opt-in local sharing E2E)`);
  process.exit(2);
}

function commandExists(command, args = ['--version']) {
  const result = spawnSync(command, args, { stdio: ['ignore', 'ignore', 'ignore'] });
  return !result.error && result.status === 0;
}

function assertPreflight() {
  if (!fs.existsSync(path.join(CHROME_APP, 'Contents', 'MacOS', 'Google Chrome'))) {
    skip(`Google Chrome is not installed at ${CHROME_APP}`);
  }
  if (!fs.existsSync(path.join(WEB_ROOT, 'node_modules', 'playwright-core'))) {
    skip('playwright-core is not installed in web/node_modules');
  }
  if (!commandExists('uv')) skip('uv is not available on PATH');
  if (!commandExists('pnpm')) skip('pnpm is not available on PATH');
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

function createFakeSttServer() {
  const state = { streamCount: 0, batchCount: 0, probeCount: 0 };
  const server = http.createServer(async (req, res) => {
    try {
      const url = new URL(req.url || '/', 'http://127.0.0.1');
      if (req.method === 'GET' && url.pathname.endsWith('/audio/transcriptions/stream')) {
        state.probeCount += 1;
        jsonResponse(res, 405, { error: 'method_not_allowed' });
        return;
      }
      if (req.method === 'POST' && url.pathname.endsWith('/audio/transcriptions/stream')) {
        await readBody(req);
        state.streamCount += 1;
        jsonResponse(res, 200, { text: `фрагмент-${state.streamCount}-${RUN_TOKEN}` });
        return;
      }
      if (req.method === 'POST' && url.pathname.endsWith('/audio/transcriptions')) {
        await readBody(req);
        state.batchCount += 1;
        jsonResponse(res, 200, { text: `batch-фрагмент-${state.batchCount}-${RUN_TOKEN}` });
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
  return [{ op: 'append', md: `### Голосовой фрагмент\n\n${replica}` }];
}

function createFakeLlmServer() {
  const state = { requests: 0 };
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

async function waitFor(description, check, timeoutMs = 10000, intervalMs = 250) {
  const deadline = Date.now() + timeoutMs;
  let lastDetail = 'no result';
  while (Date.now() < deadline) {
    try {
      const value = await check();
      if (value) return value;
      lastDetail = 'condition false';
    } catch (err) {
      lastDetail = String(err && err.message ? err.message : err).slice(0, 180);
    }
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
  throw new Error(`timed out waiting for ${description}: ${lastDetail}`);
}

async function apiRequest(page, apiPath, options = {}) {
  const method = options.method || 'GET';
  const body = options.body;
  const wantText = options.wantText === true;
  return await page.evaluate(async ({ path: requestPath, method: requestMethod, body: requestBody, wantText: requestWantsText }) => {
    const headers = { 'X-Scribe': '1' };
    const init = { method: requestMethod, headers, credentials: 'same-origin' };
    if (requestBody !== undefined) {
      headers['Content-Type'] = 'application/json';
      init.body = JSON.stringify(requestBody);
    }
    const response = await fetch(requestPath, init);
    const raw = await response.text();
    let json = null;
    try {
      json = raw ? JSON.parse(raw) : null;
    } catch {
      json = null;
    }
    return {
      status: response.status,
      ok: response.ok,
      json,
      text: requestWantsText ? raw : '',
    };
  }, { path: apiPath, method, body, wantText });
}

function errorCode(result) {
  if (!result || !result.json || typeof result.json !== 'object') return null;
  const detail = result.json.detail;
  if (!detail || typeof detail !== 'object' || Array.isArray(detail)) return null;
  return typeof detail.code === 'string' ? detail.code : null;
}

function structuredErrorMatches(result, status, code) {
  return result.status === status && errorCode(result) === code;
}

async function exportText(page, docId) {
  const result = await apiRequest(page, `/api/documents/${docId}/export`, { wantText: true });
  return result.status === 200 ? result.text : '';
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

async function documentMutationControlState(page) {
  return await page.evaluate(() => ({
    editableBlocks: document.querySelectorAll('.doc-block--editable').length,
    readonlyBlocks: document.querySelectorAll('.doc-block--readonly').length,
    blockEditor: document.querySelectorAll('.doc-block-editor').length,
    readonlyTitle: document.querySelectorAll('.title-editor__display--readonly').length,
    recordActions: document.querySelectorAll('.record-controls__actions').length,
    startRecording: document.querySelectorAll('button[aria-label="Начать запись"]').length,
    audioUpload: document.querySelectorAll('button[aria-label="Загрузить аудиофайлы"]').length,
    textUtterance: document.querySelectorAll('button[aria-label="Добавить текстовую реплику"]').length,
    proofread: document.querySelectorAll('button[aria-label="Вычитать документ"]').length,
    reprocess: document.querySelectorAll('button[aria-label="Повторная обработка"]').length,
  }));
}

function isViewOnlyMutationControlState(state) {
  return state.editableBlocks === 0 &&
    state.readonlyBlocks > 0 &&
    state.blockEditor === 0 &&
    state.readonlyTitle === 1 &&
    state.recordActions === 0 &&
    state.startRecording === 0 &&
    state.audioUpload === 0 &&
    state.textUtterance === 0 &&
    state.proofread === 0 &&
    state.reprocess === 0;
}

async function terminalUnavailableState(page) {
  return await page.evaluate(() => {
    const errorText = Array.from(document.querySelectorAll('.record-controls__error'))
      .map((item) => item.textContent || '')
      .join('\n');
    const connectionText = document.querySelector('.record-controls__connection')?.textContent || '';
    return {
      errorText,
      connectionText,
      unavailableMessage: errorText.includes('Документ недоступен'),
      connectionError: connectionText.includes('ошибка соединения'),
    };
  });
}

async function listDocuments(page) {
  const result = await apiRequest(page, '/api/documents');
  if (result.status !== 200 || !Array.isArray(result.json)) {
    throw new Error(`document list request failed status=${result.status}`);
  }
  return result.json;
}

async function listFolders(page) {
  const result = await apiRequest(page, '/api/folders');
  if (result.status !== 200 || !Array.isArray(result.json)) {
    throw new Error(`folder list request failed status=${result.status}`);
  }
  return result.json;
}

async function sharingOverview(page) {
  const result = await apiRequest(page, '/api/sharing/overview');
  if (result.status !== 200 || !result.json) {
    throw new Error(`sharing overview request failed status=${result.status}`);
  }
  return result.json;
}

async function documentState(page, docId) {
  const result = await apiRequest(page, `/api/documents/${docId}`);
  if (result.status !== 200 || !result.json) {
    return { status: result.status, utterances: [], head_version_id: null };
  }
  const detail = result.json;
  return {
    status: result.status,
    head_version_id: detail.head_version_id,
    utterances: (detail.utterances || []).map((item) => ({
      id: item.id,
      kind: item.kind,
      status: item.status,
      version_id: item.version_id,
    })),
  };
}

async function waitForManualTriggersSettled(page, docId, timeout = 10000) {
  await waitFor('manual trigger rows to settle', async () => {
    const detail = await documentState(page, docId);
    if (detail.status !== 200) return false;
    const triggers = detail.utterances.filter((item) => item.kind === 'manual_trigger');
    return triggers.every((item) => ['noop', 'applied', 'failed'].includes(item.status));
  }, timeout);
}

async function login(page, baseUrl, username, password) {
  await page.goto(`${baseUrl}/`, { waitUntil: 'domcontentloaded', timeout: 15000 });
  await page.waitForSelector('.login-form input[type="password"]', { timeout: 10000 });
  await page.fill('.login-form input[type="text"]', username);
  await page.fill('.login-form input[type="password"]', password);
  await page.click('.login-form button:has-text("Войти")');
  await page.waitForSelector('main.workspace', { timeout: 12000 });
  await page.waitForFunction((expected) =>
    document.querySelector('.app-user')?.textContent === expected,
    username,
    { timeout: 8000 },
  );
}

async function displayedUser(page) {
  return await page.evaluate(() => document.querySelector('.app-user')?.textContent || '');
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
  const docs = await listDocuments(page);
  const mine = docs.find((doc) => (doc.title || '') === title);
  if (!mine) throw new Error('created document was not found in the document list API');
  return mine.id;
}

async function seedDocumentContent(page, docId, markdown) {
  const detail = await apiRequest(page, `/api/documents/${docId}`);
  if (detail.status !== 200 || !detail.json || !detail.json.head_version_id) {
    throw new Error(`seed precondition failed status=${detail.status}`);
  }
  const put = await apiRequest(page, `/api/documents/${docId}/content`, {
    method: 'PUT',
    body: { markdown, base_version_id: detail.json.head_version_id },
  });
  if (put.status !== 200) {
    throw new Error(`seed content failed status=${put.status} code=${errorCode(put) || 'none'}`);
  }
}

async function ensureDocListOpen(page) {
  if ((await page.locator('.modal--documents').count()) === 0) {
    await page.click('button[aria-label^="Документы"]');
  }
  await page.waitForSelector('.modal--documents .doc-list', { timeout: 8000 });
}

async function closeDocList(page) {
  const close = page.locator('.modal--documents > .modal__header button').first();
  if ((await close.count()) > 0) {
    await close.click();
    await page.waitForSelector('.modal--documents', { state: 'detached', timeout: 5000 }).catch(() => {});
  }
}

async function closeShareDialog(page) {
  const close = page.locator('.modal--share > .modal__header button').first();
  if ((await close.count()) > 0) {
    await close.click();
    await page.waitForSelector('.modal--share', { state: 'detached', timeout: 5000 }).catch(() => {});
  }
}

async function ensureSharingCenterOpen(page) {
  if ((await page.locator('.modal--sharing').count()) === 0) {
    await page.click('button[aria-label^="Общий доступ"]');
  }
  await page.waitForSelector('.modal--sharing', { timeout: 8000 });
}

async function closeSharingCenter(page) {
  const close = page.locator('.modal--sharing > .modal__header button').first();
  if ((await close.count()) > 0) {
    await close.click();
    await page.waitForSelector('.modal--sharing', { state: 'detached', timeout: 5000 }).catch(() => {});
  }
}

async function clickRootCrumb(page) {
  await page.click('.modal--documents .doc-list__crumb:has-text("Корень")');
  await page.waitForTimeout(150);
}

async function navigateSharedRoot(page) {
  await ensureDocListOpen(page);
  await clickRootCrumb(page);
  await page.click('.modal--documents .doc-list__open:has-text("Общие")');
  await page.waitForFunction(() =>
    Array.from(document.querySelectorAll('.doc-list__crumb--current'))
      .some((item) => (item.textContent || '').includes('Общие')),
    null,
    { timeout: 5000 },
  );
}

async function openShareDialogForDocument(page, title) {
  await ensureDocListOpen(page);
  await clickRootCrumb(page);
  const menuSelector = `button[aria-label="Меню документа «${title}»"]`;
  await page.waitForSelector(menuSelector, { timeout: 8000 });
  await page.click(menuSelector);
  await page.click('.doc-list-menu__item:has-text("Поделиться")');
  await page.waitForSelector('.modal--share .share-invite input[type="text"]', { timeout: 8000 });
}

async function inviteThroughShareUi(page, username, permission) {
  const label = permission === 'edit' ? 'Редактирование' : 'Просмотр';
  await page.fill('.modal--share .share-invite input[type="text"]', username);
  await page.click(`.modal--share .share-invite .share-permission button:has-text("${label}")`);
  await page.click('.modal--share .share-invite button[type="submit"]');
  await page.waitForFunction((expected) =>
    Array.from(document.querySelectorAll('.modal--share .share-row')).some((row) => {
      const name = row.querySelector('.share-row__name')?.textContent || '';
      const status = row.querySelector('.share-row__status')?.textContent || '';
      return name === expected && status.includes('ожидает ответа');
    }),
    username,
    { timeout: 8000 },
  );
}

async function acceptThroughSharingCenter(page, title, permission, ownerUsername) {
  await ensureSharingCenterOpen(page);
  const row = page.locator('.modal--sharing .share-row').filter({ hasText: title }).first();
  await row.waitFor({ timeout: 8000 });
  await row.locator('button', { hasText: 'Принять' }).click();
  const shared = await waitFor('accepted shared document in recipient overview', async () => {
    const overview = await sharingOverview(page);
    return overview.shared_documents.find((item) =>
      item.document_title === title &&
      item.permission === permission &&
      item.owner_username === ownerUsername &&
      typeof item.folder_id === 'number'
    ) || null;
  });
  await page.waitForFunction(({ expectedTitle, expectedMeta }) =>
    Array.from(document.querySelectorAll('.modal--sharing .share-row')).some((item) => {
      const text = item.textContent || '';
      return text.includes(expectedTitle) && text.includes(expectedMeta) && text.includes('Открыть');
    }),
    { expectedTitle: title, expectedMeta: `${ownerUsername} · ${permission === 'edit' ? 'Редактирование' : 'Просмотр'}` },
    { timeout: 8000 },
  );
  return shared;
}

async function openSharedDocumentFromCenter(page, title) {
  const row = page.locator('.modal--sharing .share-row').filter({ hasText: title }).first();
  await row.locator('button', { hasText: 'Открыть' }).click();
  await page.waitForFunction(
    (expected) => document.querySelector('.title-editor__display')?.textContent === expected,
    title,
    { timeout: 10000 },
  );
}

async function verifySharedPlacementUiAndApi(page, docId, title, access, ownerUsername) {
  const docs = await listDocuments(page);
  const folders = await listFolders(page);
  const doc = docs.find((item) => item.id === docId);
  const sharedRoot = folders.find((item) => item.kind === 'shared' && item.parent_id === null);
  const apiOk = !!doc && !!sharedRoot &&
    doc.access === access &&
    doc.owner_username === ownerUsername &&
    typeof doc.share_id === 'number' &&
    doc.folder_id === sharedRoot.id;
  if (!apiOk) return { ok: false, rootId: sharedRoot ? sharedRoot.id : null };
  await navigateSharedRoot(page);
  const visible = await page.locator('.modal--documents .doc-list__open', { hasText: title }).count() > 0;
  await closeDocList(page);
  return { ok: visible, rootId: sharedRoot.id };
}

async function menuLabelsForDocument(page, title) {
  await navigateSharedRoot(page);
  const menuSelector = `button[aria-label="Меню документа «${title}»"]`;
  await page.waitForSelector(menuSelector, { timeout: 8000 });
  await page.click(menuSelector);
  await page.waitForSelector('.doc-list-menu', { timeout: 5000 });
  return await page.evaluate(() =>
    Array.from(document.querySelectorAll('.doc-list-menu__item')).map((item) => item.textContent || '')
  );
}

async function closeDocumentMenu(page) {
  if ((await page.locator('.doc-list-menu').count()) > 0) {
    await page.keyboard.press('Escape');
    await page.waitForSelector('.doc-list-menu', { state: 'detached', timeout: 3000 }).catch(() => {});
  }
}

async function copySharedDocumentThroughUi(page, title) {
  await navigateSharedRoot(page);
  const menuSelector = `button[aria-label="Меню документа «${title}»"]`;
  await page.click(menuSelector);
  await page.waitForSelector('.doc-list-menu', { timeout: 5000 });
  await page.click('.doc-list-menu__item:has-text("Копировать")');
  const copy = await waitFor('recipient-owned copy in document list', async () => {
    const docs = await listDocuments(page);
    return docs.find((item) =>
      item.title === COPY_TITLE &&
      item.access === 'owner' &&
      (item.folder_id ?? null) === null
    ) || null;
  });
  await closeDocList(page);
  return copy;
}

async function browserDrag(page, source, target) {
  const sourceBox = await source.boundingBox();
  const targetBox = await target.boundingBox();
  if (!sourceBox || !targetBox) {
    throw new Error('drag source or target is not visible');
  }
  const startX = sourceBox.x + Math.min(28, sourceBox.width / 2);
  const startY = sourceBox.y + sourceBox.height / 2;
  const targetX = targetBox.x + Math.min(36, targetBox.width / 2);
  const targetY = targetBox.y + targetBox.height / 2;
  await page.mouse.move(startX, startY);
  await page.mouse.down();
  await page.mouse.move(startX + 9, startY + 3, { steps: 4 });
  await page.mouse.move(targetX, targetY, { steps: 18 });
  await page.waitForTimeout(180);
  await page.mouse.up();
}

async function run() {
  assertPreflight();
  ensureWebBuild();

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'scribe-e2e-sharing-'));
  const children = [];
  const servers = [];
  let browser = null;
  let exitCode = 1;
  let docId = null;
  let copyId = null;

  try {
    const stt = createFakeSttServer();
    const llm = createFakeLlmServer();
    servers.push(stt.server, llm.server);
    const sttPort = await listen(stt.server);
    const llmPort = await listen(llm.server);
    const scribePort = await getFreePort();
    const dbPath = path.join(tmpDir, 'sharing-e2e.db');
    const databaseUrl = `sqlite+aiosqlite:///${dbPath}`;
    const baseUrl = `http://127.0.0.1:${scribePort}`;
    const childEnv = {
      ...process.env,
      SCRIBE_DATABASE_URL: databaseUrl,
      SCRIBE_HOST: '127.0.0.1',
      SCRIBE_PORT: String(scribePort),
      SCRIBE_WEB_DIST: path.join(WEB_ROOT, 'dist'),
      SCRIBE_STT_BASE_URL: `http://127.0.0.1:${sttPort}`,
      SCRIBE_STT_MODEL: 'fake-e2e-stt',
      SCRIBE_STT_API_KEY: '',
      SCRIBE_LLM_BASE_URL: `http://127.0.0.1:${llmPort}`,
      SCRIBE_LLM_MODEL: 'fake-e2e-model',
      SCRIBE_LLM_API_KEY: 'fake-e2e-llm-key',
      SCRIBE_SEMANTIC_QDRANT_URL: '',
      SCRIBE_QDRANT_API_KEY: '',
      SCRIBE_SEMANTIC_EMBEDDING_API: '',
      SCRIBE_SEMANTIC_EMBEDDING_BASE_URL: '',
      SCRIBE_SEMANTIC_EMBEDDING_MODEL: '',
      SCRIBE_EMBEDDING_API_KEY: '',
      SCRIBE_SEMANTIC_INDEX_COLLECTION: '',
      SCRIBE_SEMANTIC_INDEX_VECTOR_NAME: '',
      SCRIBE_COOKIE_SECURE: 'never',
      SCRIBE_ALLOWED_HOSTS: '127.0.0.1,localhost,::1',
      SCRIBE_ADMIN_USERNAME: '',
      PYTHONUNBUFFERED: '1',
    };

    runSyncChecked('uv', ['run', 'alembic', 'upgrade', 'head'], {
      cwd: SERVER_ROOT,
      env: childEnv,
    }, 'scratch database migration');
    for (const user of Object.values(USERS)) {
      runSyncChecked('uv', ['run', 'python', '-m', 'scribe.cli', 'user', 'add', user.username, '--password-stdin'], {
        cwd: SERVER_ROOT,
        env: childEnv,
      }, `scratch user creation ${user.username}`, `${user.password}\n`);
    }

    const serverEntry = spawnLogged('uv', ['run', 'python', '-m', 'scribe.cli'], {
      cwd: SERVER_ROOT,
      env: childEnv,
    }, path.join(tmpDir, 'scribe-server'));
    children.push(serverEntry);
    await waitForServer(baseUrl, serverEntry);
    info('infrastructure', `scribe=${scribePort} stt=${sttPort} llm=${llmPort}; scratch=enabled`);

    browser = await chromium.launch({ channel: 'chrome', headless: true });
    const ownerContext = await browser.newContext();
    const viewerContext = await browser.newContext();
    const editorContext = await browser.newContext();
    const ownerPage = await ownerContext.newPage();
    const viewerPage = await viewerContext.newPage();
    const editorPage = await editorContext.newPage();
    for (const page of [ownerPage, viewerPage, editorPage]) page.setDefaultTimeout(12000);

    await login(ownerPage, baseUrl, USERS.owner.username, USERS.owner.password);
    await login(viewerPage, baseUrl, USERS.viewer.username, USERS.viewer.password);
    await login(editorPage, baseUrl, USERS.editor.username, USERS.editor.password);
    const displayed = {
      owner: await displayedUser(ownerPage),
      viewer: await displayedUser(viewerPage),
      editor: await displayedUser(editorPage),
    };
    requireStep('01-scratch-boot-migration-three-logins',
      displayed.owner === USERS.owner.username &&
      displayed.viewer === USERS.viewer.username &&
      displayed.editor === USERS.editor.username,
      'health=200; three isolated contexts show generated canonical usernames');

    docId = await createAndTitleDocument(ownerPage, DOC_TITLE);
    const seedMarkdown = `# Общий E2E ${RUN_TOKEN}\n\n${BASE_BLOCK}\n`;
    await seedDocumentContent(ownerPage, docId, seedMarkdown);
    await waitExportContains(ownerPage, docId, BASE_BLOCK);
    await waitForManualTriggersSettled(ownerPage, docId);
    requireStep('02-owner-creates-seeds-document', docId > 0, `docId=${docId}; export contains UTF-8 base marker`);

    await openShareDialogForDocument(ownerPage, DOC_TITLE);
    await inviteThroughShareUi(ownerPage, USERS.viewer.username, 'view');
    await inviteThroughShareUi(ownerPage, USERS.editor.username, 'edit');
    await closeShareDialog(ownerPage);
    await closeDocList(ownerPage);
    const sharesAfterInvite = await apiRequest(ownerPage, `/api/documents/${docId}/shares`);
    const shareRows = Array.isArray(sharesAfterInvite.json) ? sharesAfterInvite.json : [];
    const viewerInvite = shareRows.find((item) => item.recipient_username === USERS.viewer.username);
    const editorInvite = shareRows.find((item) => item.recipient_username === USERS.editor.username);
    requireStep('03-owner-invites-viewer-editor-through-sharing-ui',
      sharesAfterInvite.status === 200 &&
      !!viewerInvite && viewerInvite.permission === 'view' && viewerInvite.status === 'pending' &&
      !!editorInvite && editorInvite.permission === 'edit' && editorInvite.status === 'pending',
      `pending viewer=${viewerInvite ? viewerInvite.id : 'missing'} editor=${editorInvite ? editorInvite.id : 'missing'}`);

    const pendingViewerGet = await apiRequest(viewerPage, `/api/documents/${docId}`);
    const pendingEditorGet = await apiRequest(editorPage, `/api/documents/${docId}`);
    requireStep('04-pending-recipient-direct-get-is-404',
      structuredErrorMatches(pendingViewerGet, 404, 'document_not_found') &&
      structuredErrorMatches(pendingEditorGet, 404, 'document_not_found'),
      `viewer=${pendingViewerGet.status}/${errorCode(pendingViewerGet) || 'none'} editor=${pendingEditorGet.status}/${errorCode(pendingEditorGet) || 'none'}`);

    const viewerShared = await acceptThroughSharingCenter(viewerPage, DOC_TITLE, 'view', USERS.owner.username);
    await openSharedDocumentFromCenter(viewerPage, DOC_TITLE);
    await closeSharingCenter(viewerPage);
    const editorShared = await acceptThroughSharingCenter(editorPage, DOC_TITLE, 'edit', USERS.owner.username);
    await openSharedDocumentFromCenter(editorPage, DOC_TITLE);
    await closeSharingCenter(editorPage);
    const viewerPlacement = await verifySharedPlacementUiAndApi(
      viewerPage, docId, DOC_TITLE, 'view', USERS.owner.username,
    );
    const editorPlacement = await verifySharedPlacementUiAndApi(
      editorPage, docId, DOC_TITLE, 'edit', USERS.owner.username,
    );
    requireStep('05-viewer-editor-accept-open-and-shared-placement-metadata',
      viewerShared.document_id === docId && editorShared.document_id === docId &&
      viewerPlacement.ok && editorPlacement.ok,
      `viewer access=view root=${viewerPlacement.rootId}; editor access=edit root=${editorPlacement.rootId}`);

    await waitDomContains(viewerPage, '.doc-interpreted', BASE_BLOCK);
    await viewerPage.click(`.doc-block:has-text("${BASE_BLOCK}")`);
    await viewerPage.waitForTimeout(300);
    const viewerControlState = await documentMutationControlState(viewerPage);
    const viewerMenuLabels = await menuLabelsForDocument(viewerPage, DOC_TITLE);
    await closeDocumentMenu(viewerPage);
    await closeDocList(viewerPage);
    const viewerMenuOk = viewerMenuLabels.includes('Копировать') &&
      !viewerMenuLabels.includes('Поделиться') &&
      !viewerMenuLabels.includes('Удалить') &&
      !viewerMenuLabels.includes('Переименовать');
    requireStep('06-viewer-content-visible-editing-recording-upload-utterance-share-delete-controls-unusable',
      viewerControlState.editableBlocks === 0 &&
      viewerControlState.readonlyBlocks > 0 &&
      viewerControlState.blockEditor === 0 &&
      viewerControlState.readonlyTitle === 1 &&
      viewerControlState.recordActions === 0 &&
      viewerControlState.startRecording === 0 &&
      viewerControlState.audioUpload === 0 &&
      viewerControlState.textUtterance === 0 &&
      viewerControlState.proofread === 0 &&
      viewerControlState.reprocess === 0 &&
      viewerMenuOk,
      `readonlyBlocks=${viewerControlState.readonlyBlocks} mutationControls=0 menu=[${viewerMenuLabels.join(',')}]`);

    const viewerDetailBefore = await apiRequest(viewerPage, `/api/documents/${docId}`);
    const exportBeforeViewerMutation = await exportText(viewerPage, docId);
    const viewerPut = await apiRequest(viewerPage, `/api/documents/${docId}/content`, {
      method: 'PUT',
      body: {
        markdown: `${seedMarkdown}\n${VIEWER_MUTATION_MARKER}\n`,
        base_version_id: viewerDetailBefore.json ? viewerDetailBefore.json.head_version_id : 1,
      },
    });
    const exportAfterViewerMutation = await exportText(viewerPage, docId);
    requireStep('07-viewer-representative-put-content-structured-403-export-unchanged',
      structuredErrorMatches(viewerPut, 403, 'edit_access_required') &&
      exportAfterViewerMutation === exportBeforeViewerMutation &&
      !exportAfterViewerMutation.includes(VIEWER_MUTATION_MARKER),
      `put=${viewerPut.status}/${errorCode(viewerPut) || 'none'} exportUnchanged=${exportAfterViewerMutation === exportBeforeViewerMutation}`);

    const copy = await copySharedDocumentThroughUi(viewerPage, DOC_TITLE);
    copyId = copy.id;
    const docsAfterCopy = await listDocuments(viewerPage);
    const originalAfterCopy = docsAfterCopy.find((item) => item.id === docId);
    const copyDetail = await apiRequest(viewerPage, `/api/documents/${copyId}`);
    requireStep('10-viewer-copy-is-distinct-private-root-original-stays-shared',
      copyId !== docId &&
      copy.access === 'owner' &&
      copy.owner_username === USERS.viewer.username &&
      (copy.folder_id ?? null) === null &&
      (copy.share_id ?? null) === null &&
      !!originalAfterCopy && originalAfterCopy.access === 'view' &&
      typeof originalAfterCopy.share_id === 'number' &&
      originalAfterCopy.folder_id !== null &&
      copyDetail.status === 200,
      `copyId=${copyId} owner=${copy.owner_username || 'missing'} privateRoot=${(copy.folder_id ?? null) === null} originalShared=${!!originalAfterCopy}`);

    await ownerPage.waitForFunction(
      (expected) => document.querySelector('.title-editor__display')?.textContent === expected,
      DOC_TITLE,
      { timeout: 5000 },
    );
    await editorPage.click(`.doc-block:has-text("${BASE_BLOCK}")`);
    await editorPage.waitForSelector('.doc-block-editor .cm-content', { timeout: 8000 });
    await editorPage.fill('.doc-block-editor .cm-content', `Блок изменён редактором ${EDITOR_MARKER}`);
    await editorPage.click('.doc-block-editor__actions button:has-text("Сохранить")');
    await waitExportContains(editorPage, docId, EDITOR_MARKER);
    await waitDomContains(ownerPage, '.doc-interpreted', EDITOR_MARKER, 10000);
    await waitExportContains(ownerPage, docId, EDITOR_MARKER);
    requireStep('08-editor-interpreted-block-edit-owner-converges-realtime-export',
      true,
      `marker=${EDITOR_MARKER}`);

    const editorMenuLabels = await menuLabelsForDocument(editorPage, DOC_TITLE);
    await closeDocumentMenu(editorPage);
    await closeDocList(editorPage);
    const editorDelete = await apiRequest(editorPage, `/api/documents/${docId}`, { method: 'DELETE' });
    const ownerStillReads = await apiRequest(ownerPage, `/api/documents/${docId}`);
    const editorMenuOk = editorMenuLabels.includes('Копировать') &&
      editorMenuLabels.includes('Переименовать') &&
      !editorMenuLabels.includes('Поделиться') &&
      !editorMenuLabels.includes('Удалить');
    requireStep('09-editor-owner-only-controls-absent-delete-403-document-remains',
      editorMenuOk &&
      structuredErrorMatches(editorDelete, 403, 'owner_access_required') &&
      ownerStillReads.status === 200,
      `delete=${editorDelete.status}/${errorCode(editorDelete) || 'none'} ownerRead=${ownerStillReads.status} menu=[${editorMenuLabels.join(',')}]`);

    await navigateSharedRoot(viewerPage);
    await pageCreateInnerFolderThroughUi(viewerPage, INNER_FOLDER);
    const foldersAfterInner = await listFolders(viewerPage);
    const viewerSharedRoot = foldersAfterInner.find((item) => item.kind === 'shared' && item.parent_id === null);
    const innerFolder = foldersAfterInner.find((item) =>
      item.name === INNER_FOLDER && viewerSharedRoot && item.parent_id === viewerSharedRoot.id
    );
    if (!innerFolder) throw new Error('inner shared folder was not created through the UI');
    const sourceRow = viewerPage.locator(`.modal--documents li.doc-list__item:has-text("${DOC_TITLE}")`).first();
    const targetFolderRow = viewerPage.locator(`.modal--documents li.doc-list__item--folder:has-text("${INNER_FOLDER}")`).first();
    await sourceRow.waitFor({ timeout: 5000 });
    await targetFolderRow.waitFor({ timeout: 5000 });
    await browserDrag(viewerPage, sourceRow, targetFolderRow);
    const movedDoc = await waitFor('browser drag/drop shared placement update', async () => {
      const docs = await listDocuments(viewerPage);
      const doc = docs.find((item) => item.id === docId);
      return doc && doc.folder_id === innerFolder.id ? doc : null;
    }, 8000, 200);
    await viewerPage.click(`.modal--documents .doc-list__open:has-text("${INNER_FOLDER}")`);
    await viewerPage.waitForSelector(`.modal--documents .doc-list__open:has-text("${DOC_TITLE}")`, { timeout: 5000 });
    await closeDocList(viewerPage);
    requireStep('11-browser-drag-drop-shared-document-into-inner-shared-folder',
      movedDoc.folder_id === innerFolder.id,
      `folderId=${innerFolder.id}; positive mouse drag/drop moved placement inside shared subtree`);

    const recipientNullPatch = await apiRequest(viewerPage, `/api/documents/${docId}`, {
      method: 'PATCH',
      body: { folder_id: null },
    });
    const docsAfterNullPatch = await listDocuments(viewerPage);
    const docAfterNullPatch = docsAfterNullPatch.find((item) => item.id === docId);
    requireStep('12-recipient-patch-private-root-null-rejected-placement-unchanged',
      structuredErrorMatches(recipientNullPatch, 422, 'invalid_folder') &&
      !!docAfterNullPatch && docAfterNullPatch.folder_id === innerFolder.id,
      `patch=${recipientNullPatch.status}/${errorCode(recipientNullPatch) || 'none'} folderId=${docAfterNullPatch ? docAfterNullPatch.folder_id : 'missing'}`);

    const ownerFolders = await listFolders(ownerPage);
    const ownerSharedRoot = ownerFolders.find((item) => item.kind === 'shared' && item.parent_id === null);
    const ownerBeforeBoundary = await apiRequest(ownerPage, `/api/documents/${docId}`);
    const ownerBoundaryPatch = await apiRequest(ownerPage, `/api/documents/${docId}`, {
      method: 'PATCH',
      body: { folder_id: ownerSharedRoot ? ownerSharedRoot.id : -1 },
    });
    const ownerAfterBoundary = await apiRequest(ownerPage, `/api/documents/${docId}`);
    requireStep('13-owner-private-document-move-into-shared-root-rejected',
      !!ownerSharedRoot &&
      structuredErrorMatches(ownerBoundaryPatch, 422, 'shared_folder_boundary') &&
      ownerBeforeBoundary.status === 200 && ownerAfterBoundary.status === 200 &&
      ownerAfterBoundary.json.folder_id === ownerBeforeBoundary.json.folder_id,
      `patch=${ownerBoundaryPatch.status}/${errorCode(ownerBoundaryPatch) || 'none'} ownerFolderId=${ownerAfterBoundary.json ? ownerAfterBoundary.json.folder_id : 'missing'}`);

    await openShareDialogForDocument(ownerPage, DOC_TITLE);
    const editorShareRow = ownerPage.locator('.modal--share .share-row')
      .filter({ hasText: USERS.editor.username })
      .first();
    await editorShareRow.waitFor({ timeout: 8000 });
    await editorShareRow.locator('.share-permission button', { hasText: 'Просмотр' }).click();
    let editorViewShare = null;
    let shareDowngradeWaitError = '';
    try {
      editorViewShare = await waitFor('owner share API editor permission view', async () => {
        const shares = await apiRequest(ownerPage, `/api/documents/${docId}/shares`);
        if (shares.status !== 200 || !Array.isArray(shares.json)) return null;
        return shares.json.find((item) =>
          item.recipient_username === USERS.editor.username &&
          item.permission === 'view' &&
          item.status === 'accepted'
        ) || null;
      }, 8000, 200);
    } catch (err) {
      shareDowngradeWaitError = String(err && err.message ? err.message : err).split('\n')[0].slice(0, 180);
    }
    let editorDialogViewPressed = false;
    try {
      await ownerPage.waitForFunction((expectedUsername) =>
        Array.from(document.querySelectorAll('.modal--share .share-row')).some((row) => {
          const name = row.querySelector('.share-row__name')?.textContent || '';
          const active = row.querySelector('.share-permission button[aria-pressed="true"]')?.textContent || '';
          return name === expectedUsername && active.includes('Просмотр');
        }),
        USERS.editor.username,
        { timeout: 8000 },
      );
      editorDialogViewPressed = true;
    } catch {
      editorDialogViewPressed = false;
    }
    await closeShareDialog(ownerPage);
    await closeDocList(ownerPage);

    let downgradeWaitError = '';
    try {
      await editorPage.waitForFunction(() => {
        const count = (selector) => document.querySelectorAll(selector).length;
        return count('.doc-block--editable') === 0 &&
          count('.doc-block--readonly') > 0 &&
          count('.doc-block-editor') === 0 &&
          count('.title-editor__display--readonly') === 1 &&
          count('.record-controls__actions') === 0 &&
          count('button[aria-label="Начать запись"]') === 0 &&
          count('button[aria-label="Загрузить аудиофайлы"]') === 0 &&
          count('button[aria-label="Добавить текстовую реплику"]') === 0 &&
          count('button[aria-label="Вычитать документ"]') === 0 &&
          count('button[aria-label="Повторная обработка"]') === 0;
      }, null, { timeout: REALTIME_DOWNGRADE_TIMEOUT_MS });
    } catch (err) {
      downgradeWaitError = String(err && err.message ? err.message : err).split('\n')[0].slice(0, 180);
    }
    const editorDowngradeControlState = await documentMutationControlState(editorPage);
    const editorDetailAfterDowngrade = await apiRequest(editorPage, `/api/documents/${docId}`);
    const editorAccessAfterDowngrade = editorDetailAfterDowngrade.json && typeof editorDetailAfterDowngrade.json === 'object'
      ? editorDetailAfterDowngrade.json.access
      : 'missing';
    requireStep('14-owner-downgrades-editor-open-client-becomes-view-only-realtime',
      editorDialogViewPressed &&
      !!editorViewShare && editorViewShare.permission === 'view' &&
      shareDowngradeWaitError === '' &&
      downgradeWaitError === '' &&
      isViewOnlyMutationControlState(editorDowngradeControlState) &&
      editorDetailAfterDowngrade.status === 200 &&
      editorAccessAfterDowngrade === 'view',
      `shareId=${editorViewShare ? editorViewShare.id : 'missing'} dialogPressed=${editorDialogViewPressed} access=${editorAccessAfterDowngrade} editable=${editorDowngradeControlState.editableBlocks} readonlyBlocks=${editorDowngradeControlState.readonlyBlocks} recordActions=${editorDowngradeControlState.recordActions} mutationControls=${editorDowngradeControlState.startRecording + editorDowngradeControlState.audioUpload + editorDowngradeControlState.textUtterance + editorDowngradeControlState.proofread + editorDowngradeControlState.reprocess} shareWait=${shareDowngradeWaitError || 'ok'} uiWait=${downgradeWaitError || 'ok'}`);

    await ensureSharingCenterOpen(viewerPage);
    const leaveRow = viewerPage.locator('.modal--sharing .share-row').filter({ hasText: DOC_TITLE }).first();
    await leaveRow.waitFor({ timeout: 8000 });
    await leaveRow.locator('button', { hasText: 'Выйти' }).click();
    await waitFor('viewer shared document to disappear from sharing overview', async () => {
      const overview = await sharingOverview(viewerPage);
      return !overview.shared_documents.some((item) => item.document_id === docId);
    });
    await closeSharingCenter(viewerPage);
    const originalAfterLeave = await apiRequest(viewerPage, `/api/documents/${docId}`);
    const copyAfterLeave = await apiRequest(viewerPage, `/api/documents/${copyId}`);
    const viewerDocsAfterLeave = await listDocuments(viewerPage);
    requireStep('15-viewer-leaves-original-404-private-copy-remains',
      structuredErrorMatches(originalAfterLeave, 404, 'document_not_found') &&
      copyAfterLeave.status === 200 &&
      !viewerDocsAfterLeave.some((item) => item.id === docId) &&
      viewerDocsAfterLeave.some((item) => item.id === copyId),
      `original=${originalAfterLeave.status}/${errorCode(originalAfterLeave) || 'none'} copy=${copyAfterLeave.status}`);

    await openShareDialogForDocument(ownerPage, DOC_TITLE);
    const removeEditorSelector = `button[aria-label="Убрать доступ: ${USERS.editor.username}"]`;
    await ownerPage.waitForSelector(removeEditorSelector, { timeout: 8000 });
    await ownerPage.click(removeEditorSelector);
    await waitFor('editor share removal in owner share list', async () => {
      const shares = await apiRequest(ownerPage, `/api/documents/${docId}/shares`);
      return shares.status === 200 && Array.isArray(shares.json) &&
        !shares.json.some((item) => item.recipient_username === USERS.editor.username);
    });
    await closeShareDialog(ownerPage);
    await closeDocList(ownerPage);

    let revokeTerminalWaitError = '';
    try {
      await editorPage.waitForFunction(() => {
        const errorText = Array.from(document.querySelectorAll('.record-controls__error'))
          .map((item) => item.textContent || '')
          .join('\n');
        const connectionText = document.querySelector('.record-controls__connection')?.textContent || '';
        return errorText.includes('Документ недоступен') || connectionText.includes('ошибка соединения');
      }, null, { timeout: REVOKE_TERMINAL_TIMEOUT_MS });
    } catch (err) {
      revokeTerminalWaitError = String(err && err.message ? err.message : err).split('\n')[0].slice(0, 180);
    }
    const editorTerminalState = await terminalUnavailableState(editorPage);
    const editorTerminalReached = revokeTerminalWaitError === '' &&
      (editorTerminalState.unavailableMessage || editorTerminalState.connectionError);

    const editorGetAfterRevoke = await apiRequest(editorPage, `/api/documents/${docId}`);
    const editorPutAfterRevoke = await apiRequest(editorPage, `/api/documents/${docId}/content`, {
      method: 'PUT',
      body: { markdown: 'revoked\n', base_version_id: 1 },
    });
    await navigateSharedRoot(editorPage);
    const editorVisibleRowsAfterRefresh = await editorPage.locator(`.modal--documents .doc-list__open:has-text("${DOC_TITLE}")`).count();
    await closeDocList(editorPage);
    const ownerFinalExport = await exportText(ownerPage, docId);
    requireStep('16-owner-revokes-editor-open-client-terminal-access-removed-owner-retains-document',
      editorTerminalReached &&
      structuredErrorMatches(editorGetAfterRevoke, 404, 'document_not_found') &&
      structuredErrorMatches(editorPutAfterRevoke, 404, 'document_not_found') &&
      editorVisibleRowsAfterRefresh === 0 &&
      ownerFinalExport.includes(EDITOR_MARKER),
      `terminal=${editorTerminalReached} unavailableMessage=${editorTerminalState.unavailableMessage} connection=${editorTerminalState.connectionText.replace(/\s+/g, ' ').trim() || 'missing'} wait=${revokeTerminalWaitError || 'ok'} editorGet=${editorGetAfterRevoke.status}/${errorCode(editorGetAfterRevoke) || 'none'} editorPut=${editorPutAfterRevoke.status}/${errorCode(editorPutAfterRevoke) || 'none'} refreshedRows=${editorVisibleRowsAfterRefresh}`);

    info('fake-services', `stt requests=${stt.state.streamCount + stt.state.batchCount} probes=${stt.state.probeCount}; llm requests=${llm.state.requests}`);
    exitCode = results.some((item) => !item.ok) ? 1 : 0;
  } catch (err) {
    console.error(`FAIL: fatal-e2e-error — ${String(err && err.message ? err.message : err).slice(0, 1000)}`);
    exitCode = 1;
  } finally {
    let browserClosed = false;
    if (browser) {
      await browser.close().catch(() => {});
      browserClosed = true;
    }
    for (const entry of children.reverse()) {
      await stopChild(entry);
    }
    for (const server of servers.reverse()) {
      await closeHttpServer(server);
    }
    fs.rmSync(tmpDir, { recursive: true, force: true });
    const scratchRemoved = !fs.existsSync(tmpDir);
    info('cleanup', `browserClosed=${browserClosed} children=stopped fakeServers=closed scratchRemoved=${scratchRemoved}`);
  }

  const passed = results.filter((item) => item.ok).length;
  const failed = results.length - passed;
  console.log(`SUMMARY: ${passed}/${results.length} passed (${failed} failed)`);
  console.log('EXACT-RUN-COMMAND: cd web && node tests/e2e-sharing-local.cjs');
  process.exit(exitCode);
}

async function pageCreateInnerFolderThroughUi(page, folderName) {
  await page.click('button[aria-label="Новая папка"]');
  await page.fill('.modal--documents .doc-list__folder-create input[type="text"]', folderName);
  await page.click('.modal--documents .doc-list__folder-create button:has-text("Создать папку")');
  await page.waitForSelector(`.modal--documents .doc-list__open:has-text("${folderName}")`, { timeout: 8000 });
}

run().catch((err) => {
  console.error(`FATAL ${String(err).slice(0, 500)}`);
  process.exit(2);
});
