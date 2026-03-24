/**
 * screenshot.js — Per-reel screenshot capture.
 *
 * Uses chrome.tabs.captureVisibleTab() via message passing to the background
 * service worker, then crops to the reel element's bounding rect.
 *
 * Falls back gracefully: if screenshot capture fails, the reel data is still
 * recorded. Screenshots are nice-to-have for CLIP classification but not
 * required — the DOM data itself is the primary capture.
 */

class ScreenshotCapture {
  constructor() {
    this.screenshots = new Map(); // reelIndex → dataURL
    this.pending = new Set();
  }

  /**
   * Capture a screenshot of the visible tab, cropped to the reel element.
   * @param {HTMLElement} element - The reel article element
   * @param {number} reelIndex - Sequential index
   */
  async capture(element, reelIndex) {
    if (this.pending.has(reelIndex)) return;
    this.pending.add(reelIndex);

    try {
      const rect = element.getBoundingClientRect();

      // Request full tab screenshot from background service worker
      const response = await chrome.runtime.sendMessage({
        type: 'capture_screenshot',
        reelIndex,
        crop: {
          x: Math.round(rect.x * window.devicePixelRatio),
          y: Math.round(rect.y * window.devicePixelRatio),
          width: Math.round(rect.width * window.devicePixelRatio),
          height: Math.round(rect.height * window.devicePixelRatio),
        },
      });

      if (response?.dataUrl) {
        // Crop the full screenshot to just the reel area
        const cropped = await this._cropImage(
          response.dataUrl,
          rect,
          window.devicePixelRatio
        );
        this.screenshots.set(reelIndex, cropped);
      }
    } catch (err) {
      console.warn(
        `[MirrorGlass] Screenshot failed for reel ${reelIndex}:`,
        err.message
      );
    } finally {
      this.pending.delete(reelIndex);
    }
  }

  /**
   * Get all captured screenshots.
   * @returns {Map<number, string>} reelIndex → JPEG data URL
   */
  getAll() {
    return this.screenshots;
  }

  /**
   * Get a specific screenshot.
   * @param {number} reelIndex
   * @returns {string|null} JPEG data URL or null
   */
  get(reelIndex) {
    return this.screenshots.get(reelIndex) || null;
  }

  /**
   * Clear all stored screenshots to free memory.
   */
  clear() {
    this.screenshots.clear();
  }

  /**
   * Crop a full-tab screenshot to a specific region and resize to 720px width.
   * @param {string} dataUrl - Full tab screenshot as data URL
   * @param {DOMRect} rect - Bounding rect of the target element (CSS pixels)
   * @param {number} dpr - Device pixel ratio
   * @returns {Promise<string>} Cropped JPEG data URL
   */
  async _cropImage(dataUrl, rect, dpr) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        try {
          const canvas = document.createElement('canvas');

          // Source dimensions (in device pixels)
          const sx = Math.max(0, Math.round(rect.x * dpr));
          const sy = Math.max(0, Math.round(rect.y * dpr));
          const sw = Math.min(
            Math.round(rect.width * dpr),
            img.width - sx
          );
          const sh = Math.min(
            Math.round(rect.height * dpr),
            img.height - sy
          );

          // Target: 720px width, maintain aspect ratio
          const targetWidth = 720;
          const scale = targetWidth / sw;
          const targetHeight = Math.round(sh * scale);

          canvas.width = targetWidth;
          canvas.height = targetHeight;

          const ctx = canvas.getContext('2d');
          ctx.drawImage(img, sx, sy, sw, sh, 0, 0, targetWidth, targetHeight);

          resolve(canvas.toDataURL('image/jpeg', 0.8));
        } catch (err) {
          reject(err);
        }
      };
      img.onerror = () => reject(new Error('Failed to load screenshot'));
      img.src = dataUrl;
    });
  }
}

// --- Global instance ---
const screenshotCapture = new ScreenshotCapture();
