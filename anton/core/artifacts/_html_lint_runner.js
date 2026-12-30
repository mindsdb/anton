// Checked-in runner for html_lint.py — not agent-authored.
// Target comes via ANTON_HTML_LINT_TARGET (env, not argv, to avoid mixing
// Chromium switches with a positional argument): a file path, loaded through
// file://, or an http(s) URL — the fullstack page served by its own running
// backend, where the relative /api/* fetches resolve.
//
// Loads the page in a hidden, sandboxed BrowserWindow and reports one JSON
// blob between RESULT_JSON_START/RESULT_JSON_END on stdout: console errors
// scoped to the target's own directory (excludes Electron's own internal
// diagnostics, e.g. its CSP warning — filtered by source, not content),
// failed local (file://) asset requests, whether the renderer crashed, and
// text drawn over other text (OVERLAP_CHECK).
//
// Network policy (onBeforeRequest below): runs automatically per cell,
// unlike a human opening the artifact, so it's tighter than normal runtime.
// Not fully closed — an external GET can still leak a little via query
// params; same order of risk the product already accepts on preview.

'use strict';

const { app, BrowserWindow } = require('electron');
const path = require('path');
const { pathToFileURL } = require('url');

app.disableHardwareAcceleration();

const SETTLE_MS = 500;
const HARD_TIMEOUT_MS = 15000; // safety net; the real enforcement is the caller's subprocess timeout

function emitAndExit(result) {
  process.stdout.write('RESULT_JSON_START\n');
  process.stdout.write(JSON.stringify(result) + '\n');
  process.stdout.write('RESULT_JSON_END\n');
  app.exit(0);
}

// Heuristic, not authoritative: true only when the body has neither visible
// text nor a non-script/style/meta child element. Catches "nothing rendered
// at all" (e.g. a page whose entire markup got swallowed as text by an
// unclosed <title>/<script>/<style> — real case found in testing) without
// flaging a legitimately content-free page that fills in later (async data,
// a splash screen). False negatives are expected (e.g. a blank <canvas>).
const EMPTY_PAGE_CHECK = `(() => {
  if (!document.body) return true;
  const NON_VISUAL = new Set(['SCRIPT', 'STYLE', 'TEMPLATE', 'LINK', 'META', 'NOSCRIPT', 'TITLE']);
  const visibleChildren = Array.from(document.body.children).filter((el) => !NON_VISUAL.has(el.tagName));
  const hasText = document.body.innerText.trim().length > 0;
  return visibleChildren.length === 0 && !hasText;
})()`;

// Text drawn on top of other text: a headline whose second line runs into
// the subtitle under it, a deck's controls over its footer. Each visible
// text run is measured as the browser drew it (Range rects follow
// transforms, so a scaled slide stage is measured as shown) and every pair
// from two unrelated elements is compared. Skipped, so a page that hides
// text on purpose is not flagged: SVG text (chart labels place themselves),
// aria-hidden and form-option text, anything nearly transparent, anything
// clipped away by an overflow ancestor, and text under a fixed or sticky
// bar with an opaque background (the bar covers it; the reader sees one).
// Web fonts are waited for (at most a second) and running animations are
// finished first, so the final frame is measured in its own type.
// At most five pairs, each named by the start of both texts.
const OVERLAP_CHECK = `(async () => {
  const root = document.body;
  if (!root) return [];
  // A web font that arrives late resets every line it sets.
  if (document.fonts) {
    await Promise.race([document.fonts.ready, new Promise((done) => setTimeout(done, 1000))]);
  }
  // Measure the final frame: an entrance animation still running at the
  // check (staggered words sliding in) is not an overlap. An infinite
  // animation cannot finish and is measured where it is.
  for (const animation of document.getAnimations ? document.getAnimations() : []) {
    try { animation.finish(); } catch (_) {}
  }
  const IGNORE = 'svg, [aria-hidden="true"], script, style, template, noscript, select, option, datalist';
  const alpha = (color) => {
    const m = /rgba?\\(([^)]+)\\)/.exec(color || '');
    if (!m) return 0;
    const parts = m[1].split(/[ ,\\/]+/).filter(Boolean);
    return parts.length > 3 ? parseFloat(parts[3]) : 1;
  };
  const pinned = (el) => {
    for (let e = el; e && e !== root; e = e.parentElement) {
      const pos = getComputedStyle(e).position;
      if (pos === 'fixed' || pos === 'sticky') return e;
    }
    return null;
  };
  const opaqueUpTo = (el, top) => {
    for (let e = el; e; e = e.parentElement) {
      const cs = getComputedStyle(e);
      if (alpha(cs.backgroundColor) >= 0.95 || cs.backgroundImage !== 'none') return true;
      if (e === top) return false;
    }
    return false;
  };
  const shown = (el) => {
    let opacity = 1;
    for (let e = el; e; e = e.parentElement) opacity *= parseFloat(getComputedStyle(e).opacity);
    return opacity >= 0.1 && getComputedStyle(el).visibility === 'visible';
  };
  const unclipped = (el, r) => {
    for (let e = el.parentElement; e && e !== document.documentElement; e = e.parentElement) {
      const cs = getComputedStyle(e);
      if (cs.overflowX === 'visible' && cs.overflowY === 'visible') continue;
      const c = e.getBoundingClientRect();
      if (r.right <= c.left || r.left >= c.right || r.bottom <= c.top || r.top >= c.bottom) return false;
    }
    return true;
  };
  const runs = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node && runs.length < 800; node = walker.nextNode()) {
    const text = node.textContent.replace(/\\s+/g, ' ').trim();
    const el = node.parentElement;
    if (!text || !el || el.closest(IGNORE) || !shown(el)) continue;
    const range = document.createRange();
    range.selectNodeContents(node);
    for (const r of range.getClientRects()) {
      if (r.width > 2 && r.height > 4 && unclipped(el, r)) runs.push({ el, r, text, pin: pinned(el) });
    }
  }
  const found = [];
  const seen = new Set();
  for (let i = 0; i < runs.length; i++) {
    for (let j = i + 1; j < runs.length; j++) {
      const a = runs[i], b = runs[j];
      if (a.el === b.el || a.el.contains(b.el) || b.el.contains(a.el)) continue;
      const w = Math.min(a.r.right, b.r.right) - Math.max(a.r.left, b.r.left);
      const h = Math.min(a.r.bottom, b.r.bottom) - Math.max(a.r.top, b.r.top);
      if (w < 8 || h < 0.4 * Math.min(a.r.height, b.r.height)) continue;
      if (a.pin !== b.pin && ((a.pin && opaqueUpTo(a.el, a.pin)) || (b.pin && opaqueUpTo(b.el, b.pin)))) continue;
      const key = a.text + '\\u0000' + b.text;
      if (seen.has(key)) continue;
      seen.add(key);
      found.push({ a: a.text.slice(0, 60), b: b.text.slice(0, 60) });
      if (found.length >= 5) return found;
    }
  }
  return found;
})()`;

app.whenReady().then(() => {
  const targetPath = process.env.ANTON_HTML_LINT_TARGET;
  const result = { consoleErrors: [], failedRequests: [], blockedRequests: [], crashed: false, crashDetails: null, emptyPage: false, overlaps: [] };

  if (!targetPath) {
    emitAndExit(result);
    return;
  }

  // "Own" scope for console errors and failed requests: the page's directory
  // for a file, the origin for a URL (the backend serves both the page and
  // its /api/*, so a failing route counts as the page's own problem).
  const httpOnly = process.env.ANTON_HTML_LINT_HTTP_ONLY === '1';
  const isUrl = /^https?:\/\//i.test(targetPath);
  // A file served over HTTP (desktop Seatbelt) is still a static page.
  const staticPage = !isUrl || process.env.ANTON_HTML_LINT_STATIC === '1';
  // The hosts a static page may reach, comma-separated; unset means jsDelivr alone.
  const allowedHosts = (process.env.ANTON_HTML_LINT_HOSTS ?? 'cdn.jsdelivr.net').split(',').filter(Boolean);
  if (httpOnly && !isUrl) {
    app.exit(2);
    return;
  }
  let targetDirUrl = isUrl
    ? (process.env.ANTON_HTML_LINT_SCOPE || new URL(targetPath).origin)
    : pathToFileURL(path.dirname(path.resolve(targetPath))).href;
  if (!targetDirUrl.endsWith('/')) targetDirUrl += '/';

  const win = new BrowserWindow({
    show: false,
    // A laptop screen, so the overlap check measures the desktop layout.
    width: 1280,
    height: 800,
    webPreferences: {
      offscreen: true,
      sandbox: true,
      contextIsolation: true,
      nodeIntegration: false,
      webSecurity: true,
    },
  });

  if (httpOnly) {
    // Artifact files are available only through the host's checked HTTP origin.
    // Keep every frame there or on the web, including server redirects.
    const restrictNavigation = (event, url) => {
      if (!/^https?:\/\//i.test(typeof url === 'string' ? url : event.url)) event.preventDefault();
    };
    win.webContents.on('will-navigate', restrictNavigation);
    win.webContents.on('will-frame-navigate', restrictNavigation);
    win.webContents.on('will-redirect', restrictNavigation);
    win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
    win.webContents.session.on('will-download', event => event.preventDefault());
    win.webContents.session.setPermissionRequestHandler((_, __, callback) => callback(false));
  }

  const hardTimeout = setTimeout(() => emitAndExit(result), HARD_TIMEOUT_MS);

  win.webContents.on('console-message', (event) => {
    // Single-event-object form (the older (event, level, message, line,
    // sourceId) callback is deprecated and warns on stderr as of this
    // Electron). `event.level` is the string "error"/"warning"/"info" here,
    // not the old numeric level.
    if (event.level !== 'error') return;
    if (!event.sourceId || !event.sourceId.startsWith(targetDirUrl)) return;
    result.consoleErrors.push({ message: event.message, line: event.lineNumber });
  });

  win.webContents.on('render-process-gone', (_event, details) => {
    result.crashed = true;
    result.crashDetails = details;
    clearTimeout(hardTimeout);
    emitAndExit(result);
  });

  win.webContents.session.webRequest.onErrorOccurred((details) => {
    if (details.url.startsWith(targetDirUrl)) {
      result.failedRequests.push({ url: details.url, error: details.error });
    }
  });

  // Over http a missing asset or an unserved route is not a network error
  // but a completed response with a 4xx/5xx status — report it the same way
  // file:// reports ERR_FILE_NOT_FOUND. Own-scope only, like the above.
  win.webContents.session.webRequest.onCompleted((details) => {
    if (details.url.startsWith(targetDirUrl) && details.statusCode >= 400) {
      result.failedRequests.push({ url: details.url, error: 'HTTP ' + details.statusCode });
    }
  });

  win.webContents.session.webRequest.onBeforeRequest((details, callback) => {
    let url;
    try {
      url = new URL(details.url);
    } catch {
      callback({ cancel: httpOnly });
      return;
    }
    if (httpOnly && !['http:', 'https:', 'ws:', 'wss:', 'data:', 'blob:', 'about:'].includes(url.protocol)) {
      callback({ cancel: true });
      return;
    }
    const isLocal = url.protocol === 'file:';
    const isLoopback = url.hostname === 'localhost' || url.hostname === '127.0.0.1' || url.hostname === '::1';
    // A static page is loaded the way the app preview and a published
    // page load it: they reach only the preview policy's hosts. Without this a
    // page that fetched a market API passed here and showed nothing there.
    const isWeb = ['http:', 'https:', 'ws:', 'wss:'].includes(url.protocol);
    if (staticPage && isWeb && !isLoopback && !allowedHosts.includes(url.hostname)) {
      result.blockedRequests.push({ url: details.url });
      callback({ cancel: true });
      return;
    }
    if (isLocal || isLoopback || details.method === 'GET') {
      callback({});
      return;
    }
    // External, state-changing request from a page its backend serves:
    // neutralize as an empty SUCCESS
    // rather than a cancel, so a correctly-written artifact's own
    // `.catch(...)` doesn't fire and log a spurious console error that
    // would be an artifact of our interception, not a real bug.
    callback({ redirectURL: 'data:text/plain,' });
  });

  (isUrl ? win.loadURL(targetPath) : win.loadFile(targetPath))
    .catch(() => {})
    .finally(() => {
      setTimeout(async () => {
        clearTimeout(hardTimeout);
        if (!result.crashed) {
          result.emptyPage = await win.webContents.executeJavaScript(EMPTY_PAGE_CHECK).catch(() => false);
          result.overlaps = await win.webContents.executeJavaScript(OVERLAP_CHECK).catch(() => []);
        }
        emitAndExit(result);
      }, SETTLE_MS);
    });
});

app.on('window-all-closed', () => {});
