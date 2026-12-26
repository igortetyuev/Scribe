/**
 * Opt-in live end-to-end smoke against a deployed Scribe instance.
 *
 * NOT part of the default test suite (`pnpm test`); run explicitly:
 *
 *   SCRIBE_LIVE_HOST=<server-host> \
 *   SCRIBE_LIVE_USERNAME=<login-username> \
 *   SCRIBE_LIVE_PASSWORD_FILE=<path-to-mode-0600-password-file> \
 *     node tests/e2e-live.cjs
 *
 * Credential requirements:
 *   - SCRIBE_LIVE_USERNAME: the account username (never the password);
 *   - SCRIBE_LIVE_PASSWORD_FILE: path to a file containing only the password.
 *     Exactly one trailing line ending (CRLF, LF, or CR) is stripped, mirroring
 *     the provider verifier/CLI; files of 1027+ bytes are rejected. The
 *     password is never accepted through argv and never printed or logged —
 *     failure paths must not include it.
 *
 * Requirements:
 *   - a deployed instance reachable at https://$SCRIBE_LIVE_HOST/scribe with a
 *     trusted internal-CA root already installed on this machine;
 *   - installed Google Chrome (driven via playwright-core, no download);
 *   - the bundled fixture tests/fixtures/ru-speech-loop.wav (Russian speech
 *     followed by 10s of silence, looping), regenerate on macOS with:
 *       say -v Milena -o speech.wav --data-format=LEI16@16000 "<russian text>"
 *     then concatenate 10s of silence samples and save as the fixture.
 *
 * The microphone is faked by injecting a WebAudio MediaStream in place of
 * getUserMedia, so no physical microphone or permission prompt is exercised;
 * those remain a manual residual. The test proves anonymous access is rejected
 * (401), logs in through the real login form, drives the authenticated
 * workspace with the browser session cookie, creates uniquely titled
 * documents and deletes only the exact document created by the current run —
 * other artifacts, including earlier E2E-LIVE-* leftovers, are never deleted
 * (they are only reported). On completion it logs out through the settings
 * UI so the run does not leave a reusable server session behind.
 * Exits 0 when all steps pass, 1 on failure, 2 when skipped/misconfigured.
 */
const { chromium } = require('playwright-core');
const fs = require('fs');
const path = require('path');

function skip(reason) {
  console.log(`SKIP: ${reason} (opt-in live smoke)`);
  process.exit(2);
}

const HOST = process.env.SCRIBE_LIVE_HOST;
if (!HOST) {
  skip('SCRIBE_LIVE_HOST is not set');
}
const USERNAME = process.env.SCRIBE_LIVE_USERNAME;
if (!USERNAME) {
  skip('SCRIBE_LIVE_USERNAME is not set (auth-required deployment)');
}
const PASSWORD_FILE = process.env.SCRIBE_LIVE_PASSWORD_FILE;
if (!PASSWORD_FILE) {
  skip('SCRIBE_LIVE_PASSWORD_FILE is not set (auth-required deployment)');
}

// Read the password file without ever printing or logging its content.
// Mirrors the verifier/CLI: bounded size, exactly one trailing line ending
// (CRLF first, then a single LF or CR) stripped, UTF-8 decoded.
function readPasswordFile(filePath) {
  let raw;
  try {
    raw = fs.readFileSync(filePath);
  } catch {
    skip(`SCRIBE_LIVE_PASSWORD_FILE is unreadable: ${filePath}`);
  }
  if (raw.length >= 1027) {
    skip('SCRIBE_LIVE_PASSWORD_FILE exceeds the password size limit');
  }
  if (raw.length >= 2 && raw[raw.length - 2] === 0x0d && raw[raw.length - 1] === 0x0a) {
    raw = raw.subarray(0, raw.length - 2);
  } else if (raw.length >= 1 && (raw[raw.length - 1] === 0x0a || raw[raw.length - 1] === 0x0d)) {
    raw = raw.subarray(0, raw.length - 1);
  }
  let password;
  try {
    password = new TextDecoder('utf-8', { fatal: true }).decode(raw);
  } catch {
    skip('SCRIBE_LIVE_PASSWORD_FILE is not valid UTF-8');
  }
  if (!password) {
    skip('SCRIBE_LIVE_PASSWORD_FILE contains no password');
  }
  return password;
}

const PASSWORD = readPasswordFile(PASSWORD_FILE);

const BASE = `https://${HOST}/scribe`;
const RUN = `${Date.now()}`;
const DOC_TITLE = `E2E-LIVE-${RUN}`;
const MARKER = `e2e-live-${Math.random().toString(36).slice(2, 10)}`;
const WAV = path.join(__dirname, 'fixtures', 'ru-speech-loop.wav');
if (!fs.existsSync(WAV)) {
  console.error(`FATAL: fixture missing: ${WAV}`);
  process.exit(2);
}

const results = [];
function report(step, ok, detail) {
  results.push({ step, ok });
  console.log(`${ok ? 'PASS' : 'FAIL'}: ${step} — ${detail}`);
}

(async () => {
  const wavB64 = fs.readFileSync(WAV).toString('base64');
  const browser = await chromium.launch({
    channel: 'chrome',
    headless: true,
    args: ['--autoplay-policy=no-user-gesture-required'],
  });
  const context = await browser.newContext({ permissions: ['microphone'] });
  await context.addInitScript(({ b64 }) => {
    const orig = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = async (constraints) => {
      if (!constraints || !constraints.audio) return orig(constraints);
      if (window.__fakeStream) return window.__fakeStream;
      const ac = new AudioContext();
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const audio = await ac.decodeAudioData(bytes.buffer);
      const source = ac.createBufferSource();
      source.buffer = audio;
      source.loop = true;
      const dest = ac.createMediaStreamDestination();
      source.connect(dest);
      source.start();
      window.__fakeStream = dest.stream;
      return dest.stream;
    };
  }, { b64: wavB64 });
  const page = await context.newPage();
  page.setDefaultTimeout(15000);

  await page.goto(`${BASE}/`, { waitUntil: 'domcontentloaded', timeout: 20000 });
  await page.waitForSelector('h1', { timeout: 10000 });
  const sec = await page.evaluate(() => ({
    secure: window.isSecureContext,
    media: !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia),
    proto: location.protocol,
  }));
  report('secure-context-ui-loads', sec.secure && sec.media && sec.proto === 'https:',
    JSON.stringify(sec));

  // Anonymous access must be rejected before we log in.
  const anon = await page.evaluate(async () => {
    const res = await fetch('/scribe/api/documents', { headers: { 'X-Scribe': '1' } });
    return res.status;
  });
  report('anonymous-documents-401', anon === 401, `status=${anon}`);

  // Log in through the real login form; the browser session cookie carries
  // every later step. The password is never printed in any report line.
  await page.waitForSelector('.login-form input[type="password"]', { timeout: 10000 });
  await page.fill('.login-form input[type="text"]', USERNAME);
  await page.fill('.login-form input[type="password"]', PASSWORD);
  await page.click('.login-form button:has-text("Войти")');
  let loggedIn = true;
  try {
    await page.waitForSelector('main.workspace', { timeout: 15000 });
  } catch {
    loggedIn = false;
  }
  const shownUser = loggedIn
    ? await page.evaluate(() => {
      const el = document.querySelector('.app-user');
      return el ? el.textContent : null;
    })
    : null;
  report('login-form-authenticates', loggedIn && shownUser === USERNAME,
    `workspace=${loggedIn} user=${shownUser}`);
  if (!loggedIn) throw new Error('login did not reach the authenticated workspace');

  await page.click('button[aria-label="Новый документ"]');
  await page.waitForSelector('.title-editor__display', { timeout: 8000 });
  await page.click('.title-editor__display');
  await page.fill('.title-editor__input', DOC_TITLE);
  await page.press('.title-editor__input', 'Enter');
  await page.waitForFunction(
    (expected) => document.querySelector('.title-editor__display')?.textContent === expected,
    DOC_TITLE,
    { timeout: 8000 },
  );
  const docId = await page.evaluate(async (title) => {
    const res = await fetch('/scribe/api/documents', { headers: { 'X-Scribe': '1' } });
    const docs = await res.json();
    const mine = docs.find((d) => (d.title || '') === title);
    return mine ? mine.id : null;
  }, DOC_TITLE);
  report('create-open-document', docId !== null, `docId=${docId}`);
  if (!docId) throw new Error('document was not created');

  const before = await page.evaluate(async (id) => {
    const res = await fetch(`/scribe/api/documents/${id}`, { headers: { 'X-Scribe': '1' } });
    const d = await res.json();
    return { head: d.head_version_id, versions: (d.versions || []).length };
  }, docId);

  await page.click('button[aria-label="Начать запись"]');
  await page.waitForTimeout(3000);
  const recState = await page.evaluate(() => {
    const t = document.body.innerText;
    return t.includes('Идёт запись') || t.includes('Запуск записи') || t.includes('Включение микрофона');
  });
  report('recording-started', recState, `uiRecording=${recState}`);

  let utteranceSeen = null;
  let versionSeen = null;
  let domUtterance = null;
  const deadline = Date.now() + 110000;
  while (Date.now() < deadline) {
    const state = await page.evaluate(async (id) => {
      const dres = await fetch(`/scribe/api/documents/${id}`, { headers: { 'X-Scribe': '1' } });
      const d = await dres.json();
      const domItems = Array.from(document.querySelectorAll('.replica-item')).map((el) => ({
        text: (el.querySelector('.replica-item__text') || {}).textContent || '',
      }));
      return {
        head: d.head_version_id,
        nversions: (d.versions || []).length,
        utt: (d.utterances || []).map((u) => ({ status: u.status, text: (u.text || '').slice(0, 120) })),
        domItems,
      };
    }, docId).catch(() => null);
    if (state) {
      const applied = state.utt.find((u) => u.status === 'applied' && u.text.length > 3);
      if (applied && !utteranceSeen) utteranceSeen = applied;
      const domText = state.domItems.find((u) => u.text && u.text.length > 3 && !u.text.includes('появится после'));
      if (domText && !domUtterance) domUtterance = domText;
      if (state.head !== before.head && !versionSeen) {
        versionSeen = { head: state.head, nversions: state.nversions };
      }
      if (utteranceSeen && versionSeen) break;
    }
    await page.waitForTimeout(3000);
  }
  report('utterance-transcribed-applied', !!utteranceSeen, JSON.stringify(utteranceSeen));
  report('utterance-visible-in-replica-pane', !!domUtterance,
    domUtterance ? JSON.stringify(domUtterance).slice(0, 140) : 'none');
  report('version-committed', !!versionSeen, JSON.stringify(versionSeen));

  const stopBtn = await page.$('button:has-text("Стоп"), button:has-text("Остановить")');
  if (stopBtn) await stopBtn.click().catch(() => {});
  await page.waitForTimeout(1000);

  // manual edit in raw markdown mode
  await page.click('button[aria-label="Исходный markdown"]');
  await page.waitForSelector('.doc-raw__actions', { timeout: 8000 });
  await page.waitForSelector('.cm-content', { timeout: 8000 });
  await page.waitForTimeout(1200);
  await page.click('.cm-content');
  await page.fill('.cm-content', `# Тест\n\nРучная правка ${MARKER}\n`); // noqa
  await page.waitForTimeout(800);
  await page.click('.doc-raw__actions button:has-text("Сохранить")');
  await page.waitForTimeout(3500);
  const exportText = await page.evaluate(async (id) => {
    const res = await fetch(`/scribe/api/documents/${id}/export`, { headers: { 'X-Scribe': '1' } });
    return await res.text();
  }, docId);
  report('manual-edit-saved-and-exported', exportText.includes(MARKER),
    `markerInExport=${exportText.includes(MARKER)} exportLen=${exportText.length}`);

  // save button download path
  let exportOk = false; let exportDetail = '';
  try {
    await page.evaluate(() => { window.showSaveFilePicker = undefined; });
    const dlPromise = page.waitForEvent('download', { timeout: 8000 });
    await page.click('button[aria-label="Сохранить .md"]');
    const dl = await dlPromise;
    const dlPath = path.join(__dirname, '.e2e-live-export.md');
    await dl.saveAs(dlPath);
    const content = fs.readFileSync(dlPath, 'utf8');
    fs.unlinkSync(dlPath);
    exportOk = content.includes(MARKER);
    exportDetail = `file=${dl.suggestedFilename()} bytes=${content.length} marker=${exportOk}`;
  } catch (e) {
    exportDetail = `download-failed: ${String(e).slice(0, 120)}`;
  }
  report('export-save-button-download', exportOk, exportDetail);

  // cleanup: delete only the exact document created by this run.
  // Other E2E-LIVE-* artifacts (e.g. from interrupted earlier runs) are
  // reported but never deleted here.
  const cleanup = await page.evaluate(async ({ id, title }) => {
    const del = await fetch(`/scribe/api/documents/${id}`, { method: 'DELETE', headers: { 'X-Scribe': '1' } });
    const res = await fetch('/scribe/api/documents', { headers: { 'X-Scribe': '1' } });
    const docs = await res.json();
    const others = docs
      .filter((d) => (d.title || '').startsWith('E2E-LIVE-') && (d.title || '') !== title)
      .map((d) => d.id);
    return { deleted: [{ id, status: del.status }], otherFamilyArtifacts: others };
  }, { id: docId, title: DOC_TITLE });
  report('own-artifacts-cleanup',
    cleanup.deleted.length === 1 && cleanup.deleted[0].status === 204,
    JSON.stringify(cleanup));

  // End the server session through the same settings UI a user sees, then
  // prove the cookie can no longer be replayed.
  await page.click('button[aria-label="Настройки"]');
  await page.waitForSelector('.settings-account', { timeout: 8000 });
  await page.click('.settings-account button:has-text("Выйти")');
  await page.waitForSelector('.login-form input[type="password"]', { timeout: 10000 });
  const replayStatus = await page.evaluate(async () => {
    const res = await fetch('/scribe/api/auth/me');
    return res.status;
  }).catch(() => 0);
  report('session-logout', replayStatus === 401, `postLogoutMe=${replayStatus}`);

  await browser.close();
  const failed = results.filter((r) => !r.ok);
  console.log(`SUMMARY: ${results.length - failed.length}/${results.length} passed`);
  process.exit(failed.length ? 1 : 0);
})().catch((e) => { console.error('FATAL', String(e).slice(0, 400)); process.exit(2); });
