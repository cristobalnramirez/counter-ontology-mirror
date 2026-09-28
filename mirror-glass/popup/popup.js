/**
 * popup.js — MirrorGlass popup UI controller.
 *
 * Start/stop capture, display status, list sessions, download exports.
 */

// ─── DOM Elements ───────────────────────────────────────────────────────────

const captureBtn = document.getElementById('captureBtn');
const captureBtnText = document.getElementById('captureBtnText');
const captureIcon = document.getElementById('captureIcon');
const statusPanel = document.getElementById('statusPanel');
const idlePanel = document.getElementById('idlePanel');
const statusMode = document.getElementById('statusMode');
const statusDuration = document.getElementById('statusDuration');
const statusReels = document.getElementById('statusReels');
const statusLastReel = document.getElementById('statusLastReel');
const lastReelRow = document.getElementById('lastReelRow');
const sessionList = document.getElementById('sessionList');
const noSessions = document.getElementById('noSessions');
const modeBtns = document.querySelectorAll('.mode-btn');

let currentMode = 'dom';
let isCapturing = false;
let statusInterval = null;

// ─── Init ───────────────────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', async () => {
  // Check current capture state
  const status = await sendBg({ type: 'popup_status' });
  if (status?.active) {
    isCapturing = true;
    currentMode = status.mode || 'dom';
    setCapturingUI(true);
    startStatusPolling();
  }

  // Set active mode button
  modeBtns.forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.mode === currentMode);
  });

  // Load sessions
  loadSessions();

  // Settings link
  document.getElementById('settingsLink').addEventListener('click', (e) => {
    e.preventDefault();
    chrome.runtime.openOptionsPage();
  });
});

// ─── Mode Selector ──────────────────────────────────────────────────────────

modeBtns.forEach((btn) => {
  btn.addEventListener('click', () => {
    if (isCapturing) return; // can't switch mode while recording
    currentMode = btn.dataset.mode;
    modeBtns.forEach((b) => b.classList.toggle('active', b === btn));
  });
});

// ─── Capture Button ─────────────────────────────────────────────────────────

captureBtn.addEventListener('click', async () => {
  if (isCapturing) {
    await stopCapture();
  } else {
    await startCapture();
  }
});

async function startCapture() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab) return;

  // Check if we're on Instagram
  if (!tab.url?.includes('instagram.com')) {
    alert('Navigate to Instagram first.');
    return;
  }

  const result = await sendBg({
    type: 'popup_start',
    mode: currentMode,
    tabId: tab.id,
  });

  if (result?.ok) {
    isCapturing = true;
    setCapturingUI(true);
    startStatusPolling();
  } else {
    alert('Failed to start: ' + (result?.error || 'unknown error'));
  }
}

async function stopCapture() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });

  const result = await sendBg({
    type: 'popup_stop',
    tabId: tab?.id,
  });

  isCapturing = false;
  setCapturingUI(false);
  stopStatusPolling();

  if (result?.session) {
    const count = result.session.reel_count || 0;
    const dur = formatDuration(result.session.duration_ms || 0);
    statusReels.textContent = `${count} reels captured (${dur})`;
  }

  // Refresh session list
  await loadSessions();
}

// ─── UI State ───────────────────────────────────────────────────────────────

function setCapturingUI(capturing) {
  if (capturing) {
    captureBtn.classList.add('recording');
    captureBtnText.textContent = 'STOP CAPTURE';
    captureIcon.innerHTML = '&#9632;'; // square (stop)
    statusPanel.style.display = 'block';
    idlePanel.style.display = 'none';
    statusMode.textContent = `Recording (${currentMode === 'dom' ? 'DOM' : 'Tab Capture'} mode)`;
  } else {
    captureBtn.classList.remove('recording');
    captureBtnText.textContent = 'START CAPTURE';
    captureIcon.innerHTML = '&#9679;'; // circle (record)
    statusPanel.style.display = 'none';
    idlePanel.style.display = 'block';
  }
}

// ─── Status Polling ─────────────────────────────────────────────────────────

function startStatusPolling() {
  updateStatus();
  statusInterval = setInterval(updateStatus, 1000);
}

function stopStatusPolling() {
  if (statusInterval) {
    clearInterval(statusInterval);
    statusInterval = null;
  }
}

async function updateStatus() {
  const status = await sendBg({ type: 'popup_status' });
  if (!status?.active) {
    isCapturing = false;
    setCapturingUI(false);
    stopStatusPolling();
    return;
  }

  statusDuration.textContent = formatDuration(status.duration || 0);
  statusReels.textContent = status.reelCount || 0;

  if (status.lastReel?.account?.username) {
    lastReelRow.style.display = 'flex';
    const dwell = status.lastReel.dwell_time_ms
      ? `(${Math.round(status.lastReel.dwell_time_ms / 1000)}s)`
      : '';
    statusLastReel.textContent = `@${status.lastReel.account.username} ${dwell}`;
  }
}

// ─── Sessions ───────────────────────────────────────────────────────────────

async function loadSessions() {
  const sessions = await sendBg({ type: 'get_sessions' });

  if (!sessions || sessions.length === 0) {
    sessionList.innerHTML = '';
    noSessions.style.display = 'block';
    return;
  }

  noSessions.style.display = 'none';
  sessionList.innerHTML = sessions
    .map(
      (s) => `
    <div class="session-item" data-id="${s.id}">
      <div class="session-info">
        <span class="session-date">${formatDate(s.savedAt)}</span>
        <span class="session-meta">
          ${s.reelCount} reels &middot; ${formatDuration(s.durationMs)} &middot; ${s.mode}
        </span>
      </div>
      <div class="session-actions">
        <button class="session-btn download" title="Download ZIP" data-id="${s.id}">&#8595;</button>
        <button class="session-btn delete" title="Delete" data-id="${s.id}">&times;</button>
      </div>
    </div>
  `
    )
    .join('');

  // Attach event listeners
  sessionList.querySelectorAll('.download').forEach((btn) => {
    btn.addEventListener('click', () => downloadSession(btn.dataset.id));
  });
  sessionList.querySelectorAll('.delete').forEach((btn) => {
    btn.addEventListener('click', async () => {
      await sendBg({ type: 'delete_session', sessionId: btn.dataset.id });
      await loadSessions();
    });
  });
}

async function downloadSession(sessionId) {
  const key = `session_data_${sessionId}`;
  const result = await chrome.storage.local.get(key);
  const data = result?.[key];

  if (!data) {
    alert('Session data not found');
    return;
  }

  if (data.capture_mode === 'tab' && data.video_data_url) {
    // Tab capture: download as .webm
    const blob = dataUrlToBlob(data.video_data_url);
    downloadBlob(blob, `mirror_${sessionId}.webm`);
    return;
  }

  // DOM capture: package as manifest.json + screenshots/ in a ZIP.
  hideExportError();
  try {
    const zipBlob = await packageDomSession(sessionId, data);
    downloadBlob(zipBlob, `mirror_${sessionId}.zip`);
  } catch (err) {
    // Loud fallback: the JSON has no screenshots, so it cannot join visual waves.
    console.error('[MirrorGlass] ZIP packaging failed:', err);
    showExportError(
      `ZIP export failed: ${err.message}. Downloaded metadata only ` +
        `(mirror_${sessionId}_NO_SCREENSHOTS.json). This session cannot join visual waves.`
    );
    // Do not depend on export.js here: it may be the thing that failed to load.
    const manifest =
      typeof buildManifest === 'function' ? buildManifest(data) : { ...data, reels: data.reels || [] };
    delete manifest.screenshots;
    manifest.reels.forEach((reel) => {
      reel.screenshot_file = null;
    });
    const blob = new Blob([JSON.stringify(manifest, null, 2)], {
      type: 'application/json',
    });
    downloadBlob(blob, `mirror_${sessionId}_NO_SCREENSHOTS.json`);
  }
}

async function packageDomSession(sessionId, data) {
  const JSZip = self.JSZip;
  if (typeof JSZip !== 'function') {
    throw new Error('JSZip is not loaded (lib/jszip.min.js missing from popup.html?)');
  }
  if (typeof buildManifest !== 'function') {
    throw new Error('buildManifest is not loaded (lib/export.js missing from popup.html?)');
  }

  const zip = new JSZip();
  const folder = zip.folder(`mirror_${sessionId}`);

  const manifest = buildManifest(data);
  const screenshotMap = data.screenshots || {};
  const ssFolder = folder.folder('screenshots');

  // Write each screenshot to exactly the path its reel's screenshot_file names.
  // Reels without a screenshot get screenshot_file = null so ingest knows.
  for (const reel of manifest.reels) {
    const dataUrl = screenshotMap[reel.reel_index] ?? screenshotMap[String(reel.reel_index)];
    if (!dataUrl) {
      reel.screenshot_file = null;
      continue;
    }
    const name = reel.screenshot_file.replace(/^screenshots\//, '');
    ssFolder.file(name, dataUrlToBlob(dataUrl));
  }

  folder.file('manifest.json', JSON.stringify(manifest, null, 2));
  return await zip.generateAsync({ type: 'blob' });
}

function showExportError(message) {
  const el = document.getElementById('exportError');
  if (!el) return;
  el.textContent = message;
  el.style.display = 'block';
}

function hideExportError() {
  const el = document.getElementById('exportError');
  if (el) el.style.display = 'none';
}

// ─── Helpers ────────────────────────────────────────────────────────────────

function sendBg(msg) {
  return new Promise((resolve) => {
    chrome.runtime.sendMessage(msg, resolve);
  });
}

function formatDuration(ms) {
  const totalSec = Math.floor(ms / 1000);
  const m = Math.floor(totalSec / 60);
  const s = totalSec % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

function formatDate(isoString) {
  const d = new Date(isoString);
  return d.toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  });
}

function dataUrlToBlob(dataUrl) {
  const [header, b64] = dataUrl.split(',');
  const mime = header.match(/:(.*?);/)?.[1] || 'application/octet-stream';
  const binary = atob(b64);
  const array = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    array[i] = binary.charCodeAt(i);
  }
  return new Blob([array], { type: mime });
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  chrome.downloads.download({ url, filename, saveAs: true });
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}
