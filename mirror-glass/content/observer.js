/**
 * observer.js — MutationObserver + IntersectionObserver for reel detection.
 *
 * Watches Instagram's DOM for reel transitions. When a new reel enters the
 * viewport, triggers data extraction, engagement tracking, and screenshot capture.
 *
 * This file is loaded first. It defines the ReelObserver class and initializes
 * it, but doesn't start capturing until told to by the background service worker.
 */

/* global engagementTracker, instagramParser, screenshotCapture */

class ReelObserver {
  constructor() {
    this.currentReel = null;
    this.currentReelElement = null;
    this.reelIndex = 0;
    this.sessionData = [];
    this.isCapturing = false;
    this.sessionStartTime = null;
    this.screenshotTimers = new Map();

    this.intersectionObserver = new IntersectionObserver(
      this._onIntersection.bind(this),
      { threshold: [0.5] }
    );

    this.mutationObserver = new MutationObserver(
      this._onMutation.bind(this)
    );
  }

  start() {
    this.isCapturing = true;
    this.reelIndex = 0;
    this.sessionData = [];
    this.sessionStartTime = Date.now();

    // Observe feed container for new children
    const feed = this._findFeedContainer();
    if (feed) {
      this.mutationObserver.observe(feed, { childList: true, subtree: true });
    }

    // Observe all existing reel articles
    this._observeExistingArticles();

    console.log('[MirrorGlass] Capture started');
  }

  stop() {
    this.isCapturing = false;

    // Finalize current reel if any
    if (this.currentReelElement) {
      this._finalizeReel(this.currentReelElement);
      this.currentReelElement = null;
    }

    this.intersectionObserver.disconnect();
    this.mutationObserver.disconnect();

    // Clear any pending screenshot timers
    for (const timer of this.screenshotTimers.values()) {
      clearTimeout(timer);
    }
    this.screenshotTimers.clear();

    const sessionDuration = Date.now() - this.sessionStartTime;
    console.log(
      `[MirrorGlass] Capture stopped: ${this.sessionData.length} reels in ${Math.round(sessionDuration / 1000)}s`
    );

    return {
      reels: this.sessionData,
      session_start: new Date(this.sessionStartTime).toISOString(),
      session_end: new Date().toISOString(),
      session_duration_ms: sessionDuration,
      reel_count: this.sessionData.length,
      platform: 'instagram',
      capture_mode: 'dom',
    };
  }

  _findFeedContainer() {
    // Try multiple selectors — Instagram's structure varies between
    // feed view, reels view, and explore view
    const candidates = [
      'main[role="main"]',
      'section main',
      'div[role="main"]',
    ];
    for (const sel of candidates) {
      const el = document.querySelector(sel);
      if (el) return el;
    }
    console.warn('[MirrorGlass] Could not find feed container');
    return document.body;
  }

  _observeExistingArticles() {
    const selectors = [
      'article[role="presentation"]',
      'article',
      'div[role="dialog"] article',
    ];
    for (const sel of selectors) {
      const articles = document.querySelectorAll(sel);
      if (articles.length > 0) {
        articles.forEach((a) => this.intersectionObserver.observe(a));
        return;
      }
    }
  }

  _onMutation(mutations) {
    if (!this.isCapturing) return;

    for (const mutation of mutations) {
      for (const node of mutation.addedNodes) {
        if (node.nodeType !== Node.ELEMENT_NODE) continue;

        // Check if the added node is an article or contains articles
        const articles = [];
        if (node.matches?.('article')) {
          articles.push(node);
        }
        const nested = node.querySelectorAll?.('article');
        if (nested) {
          articles.push(...nested);
        }

        for (const article of articles) {
          this.intersectionObserver.observe(article);
        }
      }
    }
  }

  _onIntersection(entries) {
    if (!this.isCapturing) return;

    for (const entry of entries) {
      if (entry.isIntersecting && entry.intersectionRatio >= 0.5) {
        this._onReelEnter(entry.target);
      } else if (this.currentReelElement === entry.target) {
        this._onReelExit(entry.target);
      }
    }
  }

  _onReelEnter(element) {
    // Don't re-enter the same reel
    if (this.currentReelElement === element) return;

    // Finalize previous reel
    if (this.currentReelElement) {
      this._finalizeReel(this.currentReelElement);
    }

    this.currentReelElement = element;
    this.reelIndex++;

    // Start engagement tracking
    if (typeof engagementTracker !== 'undefined') {
      engagementTracker.startTracking(element, this.reelIndex);
    }

    // Schedule screenshot after 500ms settle time
    const timer = setTimeout(() => {
      if (this.currentReelElement === element && this.isCapturing) {
        if (typeof screenshotCapture !== 'undefined') {
          screenshotCapture.capture(element, this.reelIndex);
        }
      }
      this.screenshotTimers.delete(element);
    }, 500);
    this.screenshotTimers.set(element, timer);
  }

  _onReelExit(element) {
    this._finalizeReel(element);
    this.currentReelElement = null;
  }

  _finalizeReel(element) {
    try {
      const domData =
        typeof instagramParser !== 'undefined'
          ? instagramParser.extractReelData(element, this.reelIndex)
          : { reel_index: this.reelIndex };

      const engagement =
        typeof engagementTracker !== 'undefined'
          ? engagementTracker.stopTracking(element)
          : {};

      const reelData = { ...domData, ...engagement };
      this.sessionData.push(reelData);

      // Notify background service worker
      chrome.runtime.sendMessage({
        type: 'reel_captured',
        index: this.reelIndex,
        data: reelData,
      });
    } catch (err) {
      console.error('[MirrorGlass] Error finalizing reel:', err);
      // Partial data is fine — push what we have
      this.sessionData.push({
        reel_index: this.reelIndex,
        error: err.message,
        captured_at: new Date().toISOString(),
      });
    }
  }
}

// --- Global instance ---

const reelObserver = new ReelObserver();

// Listen for commands from background / popup
chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg.type === 'start_capture') {
    reelObserver.start();
    sendResponse({ ok: true });
  } else if (msg.type === 'stop_capture') {
    const session = reelObserver.stop();
    sendResponse({ ok: true, session });
  } else if (msg.type === 'get_status') {
    sendResponse({
      capturing: reelObserver.isCapturing,
      reelCount: reelObserver.sessionData.length,
      currentIndex: reelObserver.reelIndex,
      startTime: reelObserver.sessionStartTime,
    });
  } else if (msg.type === 'get_screenshots') {
    // Collect screenshots as a plain object { index: dataUrl }
    const map = {};
    if (typeof screenshotCapture !== 'undefined') {
      for (const [index, dataUrl] of screenshotCapture.getAll()) {
        map[index] = dataUrl;
      }
    }
    sendResponse({ screenshots: map });
  }
  return true; // async response
});
