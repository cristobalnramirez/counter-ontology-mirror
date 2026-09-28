"""
Privacy helpers shared by every path that stores text from other people's posts.

Mirror analyzes motifs and discourses, never individual people, so handles are
removed from any text before it is stored.
"""

import re

MENTION_RE = re.compile(r"@[A-Za-z0-9_.]+")


def scrub_handles(text: str | None, username: str | None = None) -> str | None:
    """Remove handles from free text.

    - Every @mention becomes "@[account]".
    - The reel's own handle, when known, becomes "[account]" wherever it appears as a
      whole handle (not inside other words, and not as a hashtag).
    """
    if not text:
        return text
    out = MENTION_RE.sub("@[account]", text)
    if username:
        handle = username.strip().lstrip("@")
        if len(handle) >= 3:  # very short handles would shred ordinary words
            out = re.sub(rf"(?<![\w.#@]){re.escape(handle)}(?![\w])", "[account]", out,
                         flags=re.IGNORECASE)
    return out


def scrub_audio_label(label: str | None, username: str | None = None) -> str | None:
    """Audio labels like "someone · Original audio" name a person. Keep only "Original audio"."""
    if not label:
        return label
    lowered = label.lower()
    if "original audio" in lowered or "original sound" in lowered:
        return "Original audio"
    return scrub_handles(label, username)
