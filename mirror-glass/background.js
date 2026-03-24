/**
 * background.js — Service worker coordinating capture and screenshot relay.
 *
 * Manifest V3 service worker. Handles:
 * - Screenshot capture relay (content script can't call captureVisibleTab)
 * - Session state management
 * - Tab capture fallback mode
 * - Session storage in chrome.storage.local
 */

// ─── State ──────────────────────────────────────────────────────────────────

let captureState = {
  active: false,
  mode: 'dom', // 'dom' or 'tab'
  tabId: null,
  startTime: null,
  reelCount: 0,
  lastReel: null,
};

// Tab capture state (fallback mode)
let tabCaptureState = {
  mediaRecorder: null,
  chunks: [],
  stream: null,
};

// ─── Message Handling ───────────────────────────────────────────────────────

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  switch (msg.type) {
    case 'capture_screenshot':
      handleScreenshot(sender.tab?.id, msg)
        .then(sendResponse)
        .catch((err) => sendResponse({ error: err.message }));
      return true; // async

    case 'reel_captured':
      captureState.reelCount = msg.index;
      captureState.lastReel = msg.data;
      break;

    case 'popup_start':
      handlePopupStart(msg.mode, msg.tabId)
        .then(sendResponse)
        .catch((err) => sendResponse({ ok: false, error: err.message }));
      return true;

    case 'popup_stop':
      handlePopupStop(msg.tabId)
        .then(sendResponse)
        .catch((err) => sendResponse({ ok: false, error: err.message }));
      return true;

    case 'popup_status':
      sendResponse({
        ...captureState,
        duration: captureState.startTime
          ? Date.now() - captureState.startTime
          : 0,
      });
      break;

    case 'get_sessions':
      getSessions().then(sendResponse);
      return true;

    case 'delete_session':
      deleteSession(msg.sessionId).then(sendResponse);
      return true;
  }
});

// ─── Screenshot Relay ───────────────────────────────────────────────────────

async function handleScreenshot(tabId, msg) {
  if (!tabId) return { error: 'No tab ID' };

  try {
    const dataUrl = await chrome.tabs.captureVisibleTab(null, {
      format: 'jpeg',
      quality: 85,
    });
    return { dataUrl, reelIndex: msg.reelIndex };
  } catch (err) {
    console.warn('[MirrorGlass] captureVisibleTab failed:', err.message);
    return { error: err.message };
  }
}

// ─── Capture Start/Stop ─────────────────────────────────────────────────────

async function handlePopupStart(mode, tabId) {
  captureState = {
    active: true,
    mode: mode || 'dom',
    tabId,
    startTime: Date.now(),
    reelCount: 0,
    lastReel: null,
  };

  if (mode === 'dom') {
    // Send start command to content script
    await chrome.tabs.sendMessage(tabId, { type: 'start_capture' });
  } else if (mode === 'tab') {
    // Tab capture mode — start MediaRecorder
    await startTabCapture(tabId);
  }

  // Update badge
  chrome.action.setBadgeText({ text: 'REC' });
  chrome.action.setBadgeBackgroundColor({ color: '#e53935' });

  return { ok: true };
}

async function handlePopupStop(tabId) {
  let sessionData = null;

  if (captureState.mode === 'dom') {
    // Get session data from content script
    try {
      const response = await chrome.tabs.sendMessage(tabId || captureState.tabId, {
        type: 'stop_capture',
      });
      sessionData = response?.session || null;

      // Also collect screenshots from content script
      if (sessionData) {
        try {
          const ssResponse = await chrome.tabs.sendMessage(
            tabId || captureState.tabId,
            { type: 'get_screenshots' }
          );
          if (ssResponse?.screenshots) {
            sessionData.screenshots = ssResponse.screenshots;
          }
        } catch {
          // Screenshots are optional
        }
      }
    } catch (err) {
      console.error('[MirrorGlass] Failed to stop content script:', err);
    }
  } else if (captureState.mode === 'tab') {
    sessionData = await stopTabCapture();
  }

  // Save session
  if (sessionData) {
    const sessionId = `session_${new Date().toISOString().replace(/[:.]/g, '-')}`;
    await saveSession(sessionId, sessionData);
  }

  captureState.active = false;
  chrome.action.setBadgeText({ text: '' });

  return {
    ok: true,
    session: sessionData
      ? {
          reel_count: sessionData.reel_count || sessionData.reels?.length || 0,
          duration_ms: sessionData.session_duration_ms || 0,
        }
      : null,
  };
}

// ─── Tab Capture (Fallback Mode) ────────────────────────────────────────────

async function startTabCapture(tabId) {
  try {
    const stream = await chrome.tabCapture.capture({
      audio: true,
      video: true,
      videoConstraints: {
        mandatory: {
          maxWidth: 720,
          maxHeight: 1280,
          maxFrameRate: 10,
        },
      },
    });

    const mediaRecorder = new MediaRecorder(stream, {
      mimeType: 'video/webm;codecs=vp9,opus',
      videoBitsPerSecond: 1000000,
    });

    tabCaptureState.chunks = [];
    tabCaptureState.stream = stream;
    tabCaptureState.mediaRecorder = mediaRecorder;

    mediaRecorder.ondataavailable = (e) => {
      if (e.data.size > 0) {
        tabCaptureState.chunks.push(e.data);
      }
    };

    mediaRecorder.start(1000);
  } catch (err) {
    console.error('[MirrorGlass] Tab capture failed:', err);
    throw err;
  }
}

async function stopTabCapture() {
  return new Promise((resolve) => {
    const { mediaRecorder, chunks, stream } = tabCaptureState;

    if (!mediaRecorder) {
      resolve(null);
      return;
    }

    mediaRecorder.onstop = () => {
      const blob = new Blob(chunks, { type: 'video/webm' });
      stream?.getTracks().forEach((t) => t.stop());

      // Convert blob to data URL for storage
      const reader = new FileReader();
      reader.onloadend = () => {
        resolve({
          capture_mode: 'tab',
          platform: 'instagram',
          session_start: new Date(captureState.startTime).toISOString(),
          session_end: new Date().toISOString(),
          session_duration_ms: Date.now() - captureState.startTime,
          video_data_url: reader.result,
          video_size_bytes: blob.size,
        });
      };
      reader.readAsDataURL(blob);

      tabCaptureState = { mediaRecorder: null, chunks: [], stream: null };
    };

    mediaRecorder.stop();
  });
}

// ─── Session Storage ────────────────────────────────────────────────────────

async function saveSession(sessionId, data) {
  const sessions = (await chrome.storage.local.get('sessions'))?.sessions || {};
  sessions[sessionId] = {
    id: sessionId,
    savedAt: new Date().toISOString(),
    reelCount: data.reel_count || data.reels?.length || 0,
    durationMs: data.session_duration_ms || 0,
    mode: data.capture_mode || 'dom',
    // Store full data separately to avoid hitting storage limits on index
    hasData: true,
  };
  await chrome.storage.local.set({
    sessions,
    [`session_data_${sessionId}`]: data,
  });
}

async function getSessions() {
  const result = await chrome.storage.local.get('sessions');
  const sessions = result?.sessions || {};
  // Return sorted by date, newest first
  return Object.values(sessions).sort(
    (a, b) => new Date(b.savedAt) - new Date(a.savedAt)
  );
}

async function deleteSession(sessionId) {
  const sessions = (await chrome.storage.local.get('sessions'))?.sessions || {};
  delete sessions[sessionId];
  await chrome.storage.local.set({ sessions });
  await chrome.storage.local.remove(`session_data_${sessionId}`);
  return { ok: true };
}
