/**
 * tab-capture.js — Tab capture fallback.
 *
 * This module is used by the background service worker when the user selects
 * "Tab Capture" mode. It produces a .webm video file that can be fed into
 * the existing `mirror ingest video` pipeline.
 *
 * The actual MediaRecorder logic lives in background.js (service worker context)
 * since chrome.tabCapture is only available there. This file provides the
 * download/export logic for tab capture sessions.
 */

/**
 * Download a tab capture session as a .webm file.
 * Called from the popup when the user clicks download on a tab capture session.
 *
 * @param {string} sessionId - The session ID to download
 */
async function downloadTabCapture(sessionId) {
  const key = `session_data_${sessionId}`;
  const result = await chrome.storage.local.get(key);
  const data = result?.[key];

  if (!data?.video_data_url) {
    console.error('[MirrorGlass] No video data for session:', sessionId);
    return;
  }

  // Convert data URL to blob
  const response = await fetch(data.video_data_url);
  const blob = await response.blob();

  // Create object URL and trigger download
  const url = URL.createObjectURL(blob);
  const filename = `mirror_${sessionId}.webm`;

  await chrome.downloads.download({
    url,
    filename,
    saveAs: true,
  });

  // Clean up after a delay
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}
