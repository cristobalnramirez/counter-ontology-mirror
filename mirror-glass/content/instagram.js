/**
 * instagram.js — Instagram-specific DOM parser with selector registry.
 *
 * All selectors live in SELECTORS at the top. When Instagram changes their DOM,
 * update this one object. Don't scatter selectors across files.
 *
 * Every DOM access is wrapped in try-catch. Partial data beats a crash.
 */

// ─── Selector Registry ─────────────────────────────────────────────────────
// Update here when Instagram changes DOM structure.
// Last verified: March 2026.

const SELECTORS = {
  // Individual reel/post article
  reelArticle: 'article[role="presentation"], article',

  // Account info — multiple strategies since Instagram varies
  username: [
    'header a[role="link"] span',
    'header a[href^="/"] span',
    'a[role="link"][tabindex="0"] span',
  ],
  usernameLink: [
    'header a[role="link"][href^="/"]',
    'header a[href^="/"]',
  ],
  verifiedBadge: [
    'svg[aria-label="Verified"]',
    'span[aria-label="Verified"]',
    'svg title:contains("Verified")',
  ],

  // Caption
  captionContainer: [
    'div[data-testid="post-comment-root"]',
    'ul > li:first-child span',
    'div > span[dir="auto"]',
  ],

  // Engagement counts
  likeSection: 'section',
  likeButton: [
    'span[class] > span',
    'button[type="button"] span',
  ],

  // Audio label (reels)
  audioLabel: [
    'a[href*="/audio/"] span',
    'a[href*="/music/"] span',
    'span[class*="audio"]',
  ],

  // Sponsored indicator
  sponsoredTexts: ['Sponsored', 'Paid partnership', 'Ad'],

  // Comment link
  commentLink: [
    'a[href*="/comments/"]',
    'button span:contains("comment")',
  ],

  // Video element (for duration)
  video: 'video',
};

// ─── Parser ─────────────────────────────────────────────────────────────────

class InstagramParser {
  /**
   * Extract all available data from a reel/post article element.
   * @param {HTMLElement} element - The article element
   * @param {number} reelIndex - Sequential index in this session
   * @returns {Object} Extracted reel data
   */
  extractReelData(element, reelIndex) {
    return {
      reel_index: reelIndex,
      captured_at: new Date().toISOString(),
      account: this._extractAccount(element),
      caption: this._extractCaption(element),
      hashtags: this._extractHashtags(element),
      like_count: this._extractLikeCount(element),
      comment_count: this._extractCommentCount(element),
      audio_label: this._extractAudioLabel(element),
      is_sponsored: this._detectSponsored(element),
      is_reel: this._detectIsReel(element),
      video_duration_sec: this._extractVideoDuration(element),
      text_overlays: [], // populated by screenshot OCR in the pipeline
    };
  }

  _extractAccount(element) {
    const account = { username: null, display_name: null, verified: false };

    try {
      // Try each username selector strategy
      for (const sel of SELECTORS.usernameLink) {
        const link = element.querySelector(sel);
        if (link) {
          const href = link.getAttribute('href') || '';
          // Extract username from href like "/username/" or "/username"
          const match = href.match(/^\/([a-zA-Z0-9._]+)\/?$/);
          if (match) {
            account.username = match[1];
            // Display name is usually the text content
            const span = link.querySelector('span');
            account.display_name = span?.textContent?.trim() || account.username;
            break;
          }
        }
      }

      // Fallback: find any span inside header links
      if (!account.username) {
        for (const sel of SELECTORS.username) {
          const span = element.querySelector(sel);
          if (span?.textContent?.trim()) {
            account.username = span.textContent.trim();
            account.display_name = account.username;
            break;
          }
        }
      }

      // Check verified badge
      for (const sel of SELECTORS.verifiedBadge) {
        try {
          if (element.querySelector(sel)) {
            account.verified = true;
            break;
          }
        } catch {
          // :contains pseudo-selector may throw in querySelector
        }
      }
    } catch (err) {
      console.warn('[MirrorGlass] Failed to extract account:', err.message);
    }

    return account;
  }

  _extractCaption(element) {
    try {
      for (const sel of SELECTORS.captionContainer) {
        const container = element.querySelector(sel);
        if (container) {
          // Get all text content, joining spans
          const text = container.textContent?.trim();
          if (text && text.length > 0) {
            return text;
          }
        }
      }

      // Broader fallback: look for longer text blocks within the article
      const spans = element.querySelectorAll('span[dir="auto"]');
      for (const span of spans) {
        const text = span.textContent?.trim();
        if (text && text.length > 20) {
          return text;
        }
      }
    } catch (err) {
      console.warn('[MirrorGlass] Failed to extract caption:', err.message);
    }
    return null;
  }

  _extractHashtags(element) {
    try {
      const links = element.querySelectorAll('a[href*="/explore/tags/"]');
      return Array.from(links)
        .map((a) => {
          const href = a.getAttribute('href') || '';
          const match = href.match(/\/explore\/tags\/([^/]+)/);
          return match ? `#${match[1]}` : null;
        })
        .filter(Boolean);
    } catch (err) {
      console.warn('[MirrorGlass] Failed to extract hashtags:', err.message);
      return [];
    }
  }

  _extractLikeCount(element) {
    try {
      // Instagram renders like counts in several ways:
      // - "1,234 likes" as text
      // - "Liked by X and Y others" with a count
      // - Button with aria-label containing count
      const section = element.querySelector(SELECTORS.likeSection);
      if (!section) return null;

      // Strategy 1: Look for "X likes" pattern
      const text = section.textContent || '';
      const likeMatch = text.match(/([\d,]+)\s*likes?/i);
      if (likeMatch) {
        return this._parseCount(likeMatch[1]);
      }

      // Strategy 2: "Liked by ... and X others"
      const othersMatch = text.match(/and\s+([\d,]+)\s+others?/i);
      if (othersMatch) {
        return this._parseCount(othersMatch[1]);
      }

      // Strategy 3: aria-label on buttons
      const buttons = section.querySelectorAll('button[type="button"]');
      for (const btn of buttons) {
        const label = btn.getAttribute('aria-label') || '';
        const m = label.match(/([\d,]+)\s*likes?/i);
        if (m) return this._parseCount(m[1]);
      }
    } catch (err) {
      console.warn('[MirrorGlass] Failed to extract like count:', err.message);
    }
    return null;
  }

  _extractCommentCount(element) {
    try {
      for (const sel of SELECTORS.commentLink) {
        try {
          const link = element.querySelector(sel);
          if (link) {
            const text = link.textContent || '';
            const match = text.match(/(?:View all\s+)?([\d,]+)\s*comment/i);
            if (match) return this._parseCount(match[1]);
            // "View all X comments"
            const match2 = text.match(/([\d,]+)/);
            if (match2) return this._parseCount(match2[1]);
          }
        } catch {
          // Selector might be invalid
        }
      }
    } catch (err) {
      console.warn('[MirrorGlass] Failed to extract comment count:', err.message);
    }
    return null;
  }

  _extractAudioLabel(element) {
    try {
      for (const sel of SELECTORS.audioLabel) {
        const el = element.querySelector(sel);
        if (el?.textContent?.trim()) {
          return el.textContent.trim();
        }
      }
    } catch (err) {
      console.warn('[MirrorGlass] Failed to extract audio label:', err.message);
    }
    return null;
  }

  _detectSponsored(element) {
    try {
      const fullText = element.textContent || '';
      for (const label of SELECTORS.sponsoredTexts) {
        if (fullText.includes(label)) return true;
      }

      // Check for "Paid partnership" labels
      const spans = element.querySelectorAll('span');
      for (const span of spans) {
        const t = span.textContent?.trim()?.toLowerCase() || '';
        if (t === 'sponsored' || t === 'paid partnership' || t === 'ad') {
          return true;
        }
      }
    } catch (err) {
      console.warn('[MirrorGlass] Failed to detect sponsored:', err.message);
    }
    return false;
  }

  _detectIsReel(element) {
    try {
      // Check for video element (reels have video, static posts don't)
      if (element.querySelector(SELECTORS.video)) return true;
      // Check URL for /reel/ or /reels/
      if (window.location.pathname.includes('/reel')) return true;
    } catch {
      // ignore
    }
    return false;
  }

  _extractVideoDuration(element) {
    try {
      const video = element.querySelector(SELECTORS.video);
      if (video && video.duration && isFinite(video.duration)) {
        return Math.round(video.duration * 10) / 10;
      }
    } catch {
      // ignore
    }
    return null;
  }

  /**
   * Parse a formatted count string like "1,234" into a number.
   */
  _parseCount(str) {
    if (!str) return null;
    const cleaned = str.replace(/,/g, '').trim();
    const num = parseInt(cleaned, 10);
    return isNaN(num) ? null : num;
  }
}

// --- Global instance ---
const instagramParser = new InstagramParser();
