/**
 * engagement.js — Dwell time, scroll velocity, interaction tracking.
 *
 * Tracks per-reel behavioral signals: how long you look, how fast you scroll,
 * whether you pause, like, save, share, comment, or tap a profile.
 *
 * These signals feed the contrastive learning pipeline and provide behavioral
 * data that screen recording can only approximate through frame analysis.
 */

class EngagementTracker {
  constructor() {
    this.tracking = new Map(); // element → tracking state
    this._handlers = new Map(); // element → { scroll, click } handlers for cleanup
  }

  /**
   * Start tracking engagement for a reel element.
   * @param {HTMLElement} element - The article element
   * @param {number} reelIndex - Sequential index
   */
  startTracking(element, reelIndex) {
    // Clean up if we're already tracking this element
    if (this.tracking.has(element)) {
      this.stopTracking(element);
    }

    const state = {
      reelIndex,
      enteredAt: Date.now(),
      pauses: [],
      interactions: [],
      scrollPositions: [],
      isPaused: false,
      pauseStartedAt: null,
      lastScrollTime: Date.now(),
    };

    this.tracking.set(element, state);

    // Scroll listener — passive for performance
    const scrollHandler = () => {
      const s = this.tracking.get(element);
      if (!s) return;

      s.scrollPositions.push({ y: window.scrollY, t: Date.now() });

      // Detect pause: if no scroll for 1.5s, consider it a pause
      if (s.isPaused) {
        // User scrolled again, end the pause
        s.isPaused = false;
        if (s.pauseStartedAt) {
          s.pauses.push({
            start_ms: s.pauseStartedAt - s.enteredAt,
            duration_ms: Date.now() - s.pauseStartedAt,
          });
          s.pauseStartedAt = null;
        }
      }
      s.lastScrollTime = Date.now();
    };

    // Click listener — capture phase to catch before Instagram's handlers
    const clickHandler = (e) => {
      const s = this.tracking.get(element);
      if (!s) return;

      const relativeMs = Date.now() - s.enteredAt;
      const interaction = this._classifyClick(e, element);
      if (interaction) {
        s.interactions.push({ type: interaction, at_ms: relativeMs });
      }
    };

    window.addEventListener('scroll', scrollHandler, { passive: true });
    element.addEventListener('click', clickHandler, true);

    this._handlers.set(element, { scrollHandler, clickHandler });

    // Pause detection via periodic check
    this._startPauseDetection(element, state);
  }

  /**
   * Stop tracking and return engagement data.
   * @param {HTMLElement} element
   * @returns {Object} Engagement data for this reel
   */
  stopTracking(element) {
    const state = this.tracking.get(element);
    if (!state) return {};

    // Close any open pause
    if (state.isPaused && state.pauseStartedAt) {
      state.pauses.push({
        start_ms: state.pauseStartedAt - state.enteredAt,
        duration_ms: Date.now() - state.pauseStartedAt,
      });
    }

    // Clean up listeners
    const handlers = this._handlers.get(element);
    if (handlers) {
      window.removeEventListener('scroll', handlers.scrollHandler);
      element.removeEventListener('click', handlers.clickHandler, true);
      this._handlers.delete(element);
    }

    // Clear pause detection interval
    if (state.pauseInterval) {
      clearInterval(state.pauseInterval);
    }

    this.tracking.delete(element);

    const dwellMs = Date.now() - state.enteredAt;
    const totalPauseMs = state.pauses.reduce((sum, p) => sum + p.duration_ms, 0);
    const velocity = this._calculateScrollVelocity(state.scrollPositions);

    return {
      dwell_time_ms: dwellMs,
      scroll_velocity_px_per_sec: velocity,
      entered_viewport_at: new Date(state.enteredAt).toISOString(),
      exited_viewport_at: new Date().toISOString(),
      rewatched: false,
      paused: state.pauses.length > 0,
      pause_count: state.pauses.length,
      pause_duration_ms: totalPauseMs,
      interaction_events: state.interactions,
      liked: state.interactions.some((e) => e.type === 'like'),
      commented: state.interactions.some((e) => e.type === 'comment'),
      shared: state.interactions.some((e) => e.type === 'share'),
      saved: state.interactions.some((e) => e.type === 'save'),
      tapped_profile: state.interactions.some((e) => e.type === 'profile_tap'),
    };
  }

  /**
   * Classify a click event as an interaction type.
   */
  _classifyClick(event, _articleElement) {
    try {
      // Walk up from the click target looking for identifiable elements
      let target = event.target;
      for (let i = 0; i < 8 && target; i++) {
        const ariaLabel = (target.getAttribute?.('aria-label') || '').toLowerCase();
        const svgLabel = target.querySelector?.('svg')?.getAttribute?.('aria-label')?.toLowerCase() || '';
        const label = ariaLabel || svgLabel;

        if (label.includes('like') && !label.includes('unlike')) return 'like';
        if (label.includes('unlike')) return 'unlike';
        if (label.includes('save')) return 'save';
        if (label.includes('share')) return 'share';
        if (label.includes('comment')) return 'comment';

        // Profile tap — clicking on username link
        const href = target.getAttribute?.('href') || '';
        if (href.match(/^\/[a-zA-Z0-9._]+\/?$/) && target.tagName === 'A') {
          return 'profile_tap';
        }

        target = target.parentElement;
      }
    } catch {
      // ignore — DOM traversal can throw in edge cases
    }
    return null;
  }

  /**
   * Detect pauses: if no scroll event for >1.5s, mark as paused.
   */
  _startPauseDetection(element, state) {
    state.pauseInterval = setInterval(() => {
      const s = this.tracking.get(element);
      if (!s) return;

      const timeSinceScroll = Date.now() - s.lastScrollTime;
      if (timeSinceScroll > 1500 && !s.isPaused) {
        s.isPaused = true;
        s.pauseStartedAt = Date.now();
      }
    }, 500);
  }

  /**
   * Calculate average scroll velocity from position samples.
   */
  _calculateScrollVelocity(positions) {
    if (positions.length < 2) return 0;
    const first = positions[0];
    const last = positions[positions.length - 1];
    const dtSec = (last.t - first.t) / 1000;
    if (dtSec === 0) return 0;
    const dy = Math.abs(last.y - first.y);
    return Math.round(dy / dtSec);
  }
}

// --- Global instance ---
const engagementTracker = new EngagementTracker();
