/**
 * export.js — Session export utilities.
 *
 * Handles packaging DOM capture sessions into a format consumable by
 * `mirror ingest browser`. Also handles collecting screenshots from
 * the content script context.
 */

/**
 * Collect screenshots from the content script and associate them with
 * session reel data.
 *
 * @param {number} tabId - Active tab ID
 * @returns {Promise<Object>} Map of reelIndex → JPEG data URL
 */
async function collectScreenshots(tabId) {
  return new Promise((resolve) => {
    chrome.tabs.sendMessage(tabId, { type: 'get_screenshots' }, (response) => {
      resolve(response?.screenshots || {});
    });
  });
}

/**
 * Build the manifest.json content for a DOM capture session.
 *
 * @param {Object} sessionData - Raw session data from the content script
 * @returns {Object} Cleaned manifest ready for mirror ingest browser
 */
function buildManifest(sessionData) {
  return {
    mirror_glass_version: '0.1.0',
    capture_mode: sessionData.capture_mode || 'dom',
    platform: sessionData.platform || 'instagram',
    session_start: sessionData.session_start,
    session_end: sessionData.session_end,
    session_duration_ms: sessionData.session_duration_ms,
    reel_count: sessionData.reel_count || sessionData.reels?.length || 0,
    browser: navigator.userAgent,
    reels: (sessionData.reels || []).map((reel, i) => ({
      reel_index: reel.reel_index ?? i + 1,
      captured_at: reel.captured_at,
      screenshot_file: `screenshots/reel_${String(reel.reel_index ?? i + 1).padStart(3, '0')}.jpg`,

      // DOM-extracted data
      account: reel.account || null,
      caption: reel.caption || null,
      hashtags: reel.hashtags || [],
      like_count: reel.like_count ?? null,
      comment_count: reel.comment_count ?? null,
      audio_label: reel.audio_label || null,
      is_sponsored: reel.is_sponsored || false,
      is_reel: reel.is_reel ?? true,
      video_duration_sec: reel.video_duration_sec ?? null,

      // Engagement signals
      dwell_time_ms: reel.dwell_time_ms ?? null,
      scroll_velocity_px_per_sec: reel.scroll_velocity_px_per_sec ?? null,
      entered_viewport_at: reel.entered_viewport_at || null,
      exited_viewport_at: reel.exited_viewport_at || null,
      paused: reel.paused || false,
      pause_count: reel.pause_count || 0,
      pause_duration_ms: reel.pause_duration_ms || 0,
      liked: reel.liked || false,
      commented: reel.commented || false,
      shared: reel.shared || false,
      saved: reel.saved || false,
      tapped_profile: reel.tapped_profile || false,
      interaction_events: reel.interaction_events || [],
    })),
  };
}
