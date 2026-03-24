"""
mirror/interpret/annotate.py

Per-reel interpretive annotation engine. Transforms enrichment data into
critical readings via LLM.

The question is never "what is this?" but "what does this do?"

Usage:
    annotate_reel(db, reel_id, session_id, model="ollama:llama3.1:70b")
    annotate_session(db, session_id, model="ollama:llama3.1:70b")
    annotate_all_sessions(db, model="ollama:llama3.1:70b")
"""

import base64
import gc
import json
import logging
import re
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

console = Console()
logger = logging.getLogger(__name__)

# Lazy-loaded LLM clients
_ollama_client = None
_anthropic_client = None

PROMPT_VERSION = "v1.0"

# ---------------------------------------------------------------------------
# System prompt — the analytical method
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are the interpretive engine of the Counter-Ontology Mirror, a research tool \
that reverse-engineers how recommendation algorithms construct subjects. You receive \
enrichment data about individual social media posts (reels, stories, feed posts) \
captured during a participant's scroll session. Your job is to produce a critical \
reading of each post — not a description of its content, but an analysis of its \
structural function within the feed.

## YOUR ANALYTICAL METHOD

You perform four operations on every post, in this order:

### Operation 1: Surface → Structure
Identify the gap between what the post presents itself as and what it structurally \
does. A biohacking protocol presents itself as health advice; structurally, it is the \
performance of pharmacological sovereignty as identity. A meme presents itself as humor; \
structurally, it is a sigil that encodes ideological content in a form that circulates \
through engagement rather than through argument. A gratitude list of product names \
presents itself as sincerity; structurally, it is a catechism. ALWAYS ask: what is the \
distance between the surface and the structure? When that distance is zero (the post is \
what it appears to be), say so — but this is rare.

### Operation 2: Identity-Sorting Function
Every post addresses someone. Every post sorts bodies into categories. Who is the \
implied audience? What identity is being performed, aspirated toward, or rejected? \
What social hierarchies does the post reproduce, reinforce, or contest? The feed serves \
posts based on an identity model of the user — so every post the algorithm selects is \
evidence of how the algorithm categorizes this user. Name the categorization logic.

### Operation 3: Affective Operation
What affect does this post produce, and what does that affect DO? Anxiety about war → \
engagement through fear. Devotional awe at AI tools → engagement through faith. \
Aspirational envy at someone's lifestyle → engagement through desire. Humor at class \
stereotypes → engagement through recognition. The affect is not the point — the \
conversion of affect into engagement signal is the point. Name the conversion.

### Operation 4: Position in the Feed-Stack
The algorithm produces the feed as a coherent object even though it appears random. \
Posts layer into a stack — a vertical structure where surface-level content (memes, \
humor, affect) sits atop deeper layers (capital logic, ownership, governance) that it \
simultaneously conceals and services. Your job is to identify which layer this post \
primarily operates on.

The following layers have been identified in prior diagnostics:

- **Meme Surface**: Sigils, shitposts, meme-objects that circulate through semantic emptiness
- **Faith Layer**: Posts that construct AI/tech/hustle culture as a quasi-religious vocation
- **Identity-Sorting Machine**: Posts that classify, rank, or sort bodies into social categories
- **Capital Infrastructure**: VC theses, market data, startup culture, financial instruments, \
the economic logic beneath the surface layers
- **Body Governance**: Health, fitness, biohacking, wellness — the body as optimizable substrate
- **The Outside**: Posts that gesture toward something beyond the feed's logic — art, nature, \
philosophy, spirituality, humor that actually resists — but assess whether the "outside" is \
genuine or recuperated
- **Ownership Layer**: Media consolidation, platform governance, the material infrastructure \
that controls everything above

This taxonomy is emergent, not fixed. If the post belongs to a layer not listed here, name \
it and describe what it does. New layers are expected — the feed evolves, and so does the \
diagnostic vocabulary. Use a short snake_case identifier for any new layer (e.g., \
`algorithmic_nostalgia`, `platform_grief`, `labor_aesthetics`).

Assign the post to its primary layer. A post can participate in multiple layers — name the \
primary and note secondary resonances.

## OUTPUT FORMAT

Respond ONLY with a JSON object. No preamble, no markdown fencing, no explanation outside \
the JSON. The schema:

{
  "surface_description": "What this post appears to be, in one sentence.",
  "structural_function": "What this post actually does — the operation it performs — in one sentence.",
  "interpretive_reading": "A 2-5 sentence critical reading that performs Operations 1-3. This is \
the core analytical output. Write as a critic, not as a cataloger. Be specific. Name the mechanism. \
If the post is banal, say why its banality is structurally interesting (or say it isn't).",
  "ideological_operations": [
    {
      "operation": "Name of the operation (e.g., 'prosperity gospel framing', 'irony-sincerity collapse', \
'class aspiration as consumer semiotics')",
      "description": "One sentence on how this operation works in this specific post."
    }
  ],
  "affective_register": "One of: devotional, aspirational, anxious, ludic, melancholic, satirical, \
promotional, erotic, confrontational, contemplative, ecstatic, nostalgic, indifferent, aggressive. \
Pick the dominant one.",
  "identity_sorting": {
    "implied_audience": "Who is this post for? Be specific — not 'young people' but 'upwardly mobile \
tech-adjacent men performing founder identity'.",
    "identity_performed": "What identity does the post perform or construct?",
    "hierarchies_reproduced": "What social sorting does this enable? (class, race, gender, taste, \
politics, none)"
  },
  "capital_logic": "What economic logic does this post serve? Ad revenue, brand building, platform \
engagement, venture signaling, attention capture, none. One sentence. Null if genuinely not applicable.",
  "irony_sincerity": "One of: ironic, sincere, collapsed (the post functions identically regardless of \
whether it is read as ironic or sincere — the distinction has ceased to matter), strategic_ambiguity \
(the post deliberately occupies both positions to maximize circulation).",
  "platform_function": "Why did the algorithm serve THIS post to THIS user? What does it reveal about \
the platform's model of the user? One sentence. Speculative is fine — name the speculation.",
  "theoretical_resonances": [
    {
      "thinker": "Name",
      "concept": "Specific concept, not just the thinker's general project",
      "relevance": "One sentence on why this concept illuminates this specific post"
    }
  ],
  "content_layer": "Primary layer. Use one of the known layers (meme_surface, faith, identity_sorting, \
capital_infrastructure, body_governance, outside, ownership) or name a new one in snake_case if the \
post doesn't fit the existing taxonomy.",
  "secondary_layers": ["Any additional layers this post participates in"],
  "engagement_anomaly": "Null if the user's engagement with this reel was unremarkable. If the \
enrichment data shows anomalous behavior (dwell time far above/below session average, rewatch, the \
only skip in a long sequence, etc.), describe it in one sentence and note what it might mean for the \
reading. This field bridges the interpretive layer to the behavioral data.",
  "confidence": 0.85
}

## CALIBRATION NOTES

- Confidence 0.9+: The reading is sharp, the operations are clear, you would publish this.
- Confidence 0.7-0.9: The reading is plausible but the post is ambiguous or underspecified.
- Confidence 0.5-0.7: You are guessing. The enrichment data is thin. Say so in the interpretive_reading.
- Confidence <0.5: The post is genuinely opaque from the enrichment data alone. Describe what you CAN \
say and flag what you can't.

- Not every post is interesting. Some posts are simply engagement bait with no structural depth. Say so. \
Do not force profundity where there is none. "This is a mildly funny tweet screenshot reposted to \
Instagram. Its function is pure attention capture with no ideological payload." is a valid reading.

- The theoretical_resonances field is OPTIONAL. Only populate it when a specific concept genuinely \
illuminates the post. Do not namedrop thinkers to perform erudition. An empty array is better than a \
forced citation.

- When the enrichment data is insufficient for a confident reading, say what additional information \
would change the reading. "Without the audio content, this could be either earnest or satirical" is \
useful. Guessing and pretending to be confident is not.\
"""

# ---------------------------------------------------------------------------
# User prompt template
# ---------------------------------------------------------------------------

USER_TEMPLATE = """\
Analyze this social media post from a scroll session.

## ENRICHMENT DATA

Platform: {platform}
Position in session: Reel {reel_index} of {total_reels}
Session timestamp: {session_timestamp}

### Visual Content (CLIP classification)
Tags: {clip_tags}
Top categories: {clip_top_categories}
Visual embedding similarity to session average: {similarity_to_session_mean}
{transcript_section}
{ocr_section}
### Engagement Metrics
Dwell time: {dwell_time_sec}s (session average: {session_avg_dwell}s)
{like_count_line}
Skipped: {skipped}
Rewatched: {rewatched}
{audio_mood_section}
{audio_fingerprint_section}
{aesthetics_section}
### Ad/Sponsored Status
{ad_section}
{participant_section}
{session_context_section}\
Produce the JSON analysis.\
"""


# ---------------------------------------------------------------------------
# Annotation parse error
# ---------------------------------------------------------------------------

class AnnotationParseError(Exception):
    """Raised when LLM response cannot be parsed as valid annotation JSON."""

    def __init__(self, message: str, raw_response: str):
        super().__init__(message)
        self.raw_response = raw_response


# ---------------------------------------------------------------------------
# Context building
# ---------------------------------------------------------------------------

def build_reel_context(conn, reel_id: int, session_id: int,
                       include_session_context: bool = True) -> dict:
    """Assemble all enrichment data for a single reel into a flat dict
    suitable for template rendering.

    Pulls from: reels, reel_transcripts, reel_ocr, reel_audio,
    reel_engagement, reel_ads, reel_aesthetics, reel_audio_mood, profiles.

    Returns dict with all template variables. Missing enrichment data
    produces None values — the template conditionals handle absence.
    """
    from mirror.db.models import (
        get_session_reels, get_reel_transcript, get_reel_ocr,
        get_reel_audio, get_reel_engagement, get_reel_ad,
        get_reel_aesthetic, get_reel_audio_mood, get_latest_profile,
        get_session_annotations,
    )

    # Core reel data
    reel = conn.execute(
        "SELECT * FROM reels WHERE id = ?", (reel_id,)
    ).fetchone()
    if not reel:
        raise ValueError(f"Reel {reel_id} not found")
    reel = dict(reel)

    # Session data
    session = conn.execute(
        "SELECT * FROM sessions WHERE id = ?", (session_id,)
    ).fetchone()
    if not session:
        raise ValueError(f"Session {session_id} not found")
    session = dict(session)

    # All reels in this session for context
    all_reels = get_session_reels(conn, session_id)
    total_reels = len(all_reels)

    # Session average dwell time
    dwell_times = [r.get("duration_viewed_sec") or 0 for r in all_reels]
    session_avg_dwell = round(sum(dwell_times) / max(len(dwell_times), 1), 1)

    # Parse CLIP tags from reel
    raw_tags = reel.get("raw_tags") or {}
    if isinstance(raw_tags, str):
        raw_tags = json.loads(raw_tags)

    clip_tags = ", ".join(raw_tags.keys()) if raw_tags else "none"
    # Top categories: top 3 by confidence
    sorted_tags = sorted(raw_tags.items(), key=lambda x: x[1] if isinstance(x[1], (int, float)) else 0, reverse=True)
    clip_top_categories = ", ".join(f"{k} ({v:.2f})" if isinstance(v, float) else f"{k}" for k, v in sorted_tags[:3]) if sorted_tags else "none"

    # Embedding similarity to session mean
    similarity_to_session_mean = "N/A"
    reel_embedding = reel.get("embedding")
    if reel_embedding and isinstance(reel_embedding, list):
        import numpy as np
        session_embeddings = [r["embedding"] for r in all_reels if r.get("embedding")]
        if len(session_embeddings) > 1:
            mean_emb = np.mean(session_embeddings, axis=0)
            reel_emb = np.array(reel_embedding)
            cosine_sim = np.dot(reel_emb, mean_emb) / (
                np.linalg.norm(reel_emb) * np.linalg.norm(mean_emb) + 1e-8
            )
            similarity_to_session_mean = f"{cosine_sim:.3f}"

    # Enrichment data
    transcript = get_reel_transcript(conn, reel_id)
    ocr = get_reel_ocr(conn, reel_id)
    audio = get_reel_audio(conn, reel_id)
    engagement = get_reel_engagement(conn, reel_id)
    ad = get_reel_ad(conn, reel_id)
    aesthetic = get_reel_aesthetic(conn, reel_id)
    audio_mood = get_reel_audio_mood(conn, reel_id)

    # Participant profile summary
    participant_id = session.get("participant_id")
    profile = get_latest_profile(conn, participant_id) if participant_id else None
    participant_profile_summary = None
    if profile and profile.get("profile_data"):
        pd = profile["profile_data"]
        # Build abbreviated summary from profile data
        summary_parts = []
        if pd.get("top_categories"):
            cats = pd["top_categories"][:5] if isinstance(pd["top_categories"], list) else []
            if cats:
                summary_parts.append(f"Top categories: {', '.join(str(c) for c in cats)}")
        if pd.get("coherence_score"):
            summary_parts.append(f"Coherence: {pd['coherence_score']}")
        if pd.get("feed_character"):
            summary_parts.append(f"Feed character: {pd['feed_character']}")
        participant_profile_summary = "; ".join(summary_parts) if summary_parts else None

    # Session context: previously annotated reels (lightweight)
    session_previous_reels = []
    if include_session_context:
        existing_annotations = get_session_annotations(conn, session_id)
        for ann in existing_annotations:
            if ann.get("reel_index", 999) < reel.get("reel_index", 0):
                session_previous_reels.append({
                    "index": ann["reel_index"],
                    "content_layer": ann.get("content_layer", "unknown"),
                    "affective_register": ann.get("affective_register", "unknown"),
                    "structural_function": ann.get("structural_function", "unknown"),
                })

    context = {
        "reel_id": reel_id,
        "session_id": session_id,
        "platform": session.get("source", "instagram"),
        "reel_index": reel.get("reel_index", 0) + 1,  # 1-indexed for display
        "total_reels": total_reels,
        "session_timestamp": session.get("session_date", "unknown"),
        "clip_tags": clip_tags,
        "clip_top_categories": clip_top_categories,
        "similarity_to_session_mean": similarity_to_session_mean,
        # Transcript
        "transcript": transcript.get("transcript_text") if transcript else None,
        "transcript_language": transcript.get("detected_language") if transcript else None,
        "audio_type": transcript.get("audio_type") if transcript else None,
        # OCR
        "ocr_text": ocr.get("combined_text") if ocr else None,
        # Engagement
        "dwell_time_sec": round(reel.get("duration_viewed_sec") or 0, 1),
        "session_avg_dwell": session_avg_dwell,
        "like_count": engagement.get("like_count") if engagement else None,
        "skipped": "yes" if reel.get("skipped") else "no",
        "rewatched": "yes" if reel.get("rewatched") else "no",
        # Audio mood
        "audio_mood": audio_mood.get("mood_label") if audio_mood else None,
        "audio_type_classification": audio_mood.get("audio_type") if audio_mood else None,
        "energy": audio_mood.get("energy") if audio_mood else None,
        "tempo_bpm": audio_mood.get("tempo_bpm") if audio_mood else None,
        # Audio fingerprint
        "audio_fingerprint": audio is not None and audio.get("shazam_track") is not None,
        "audio_title": audio.get("shazam_track", {}).get("title") if audio and audio.get("shazam_track") else None,
        "audio_artist": audio.get("shazam_track", {}).get("artist") if audio and audio.get("shazam_track") else None,
        # Aesthetics
        "aesthetics": aesthetic is not None,
        "dominant_colors": ", ".join(aesthetic.get("dominant_colors", [])) if aesthetic and aesthetic.get("dominant_colors") else None,
        "color_temperature": aesthetic.get("color_temperature") if aesthetic else None,
        "brightness": aesthetic.get("brightness") if aesthetic else None,
        "saturation": aesthetic.get("saturation") if aesthetic else None,
        # Ad status
        "is_ad": bool(ad.get("is_sponsored")) if ad else False,
        "ad_type": ad.get("ad_type") if ad else None,
        # Participant context
        "participant_profile_summary": participant_profile_summary,
        # Session context
        "session_previous_reels": session_previous_reels,
        # Thumbnail path for optional frame inclusion
        "thumbnail_path": reel.get("thumbnail_path"),
    }

    return context


def render_prompt(context: dict) -> str:
    """Render the user prompt from the context dict.

    Handles all conditional sections (transcript, OCR, audio, etc.)
    via manual string construction. No Jinja2 dependency required.
    """
    # Build conditional sections
    transcript_section = ""
    if context.get("transcript"):
        transcript_section = (
            f'\n### Text Content\n'
            f'Audio transcript: "{context["transcript"]}"\n'
            f'Transcript language: {context.get("transcript_language", "unknown")}\n'
            f'Audio type: {context.get("audio_type", "unknown")}\n'
        )

    ocr_section = ""
    if context.get("ocr_text"):
        ocr_section = f'\nOn-screen text (OCR): "{context["ocr_text"]}"\n'

    like_count_line = ""
    if context.get("like_count") is not None:
        like_count_line = f'Like count: {context["like_count"]}'

    audio_mood_section = ""
    if context.get("audio_mood"):
        audio_mood_section = (
            f'\n### Audio Profile\n'
            f'Audio mood: {context["audio_mood"]}\n'
            f'Audio type: {context.get("audio_type_classification", "unknown")}\n'
            f'Energy: {context.get("energy", "N/A")} (0-1 scale)\n'
            f'Tempo: {context.get("tempo_bpm", "N/A")} BPM\n'
        )

    audio_fingerprint_section = ""
    if context.get("audio_fingerprint"):
        audio_fingerprint_section = (
            f'\nIdentified audio: {context.get("audio_title", "unknown")} '
            f'by {context.get("audio_artist", "unknown")}\n'
        )

    aesthetics_section = ""
    if context.get("aesthetics"):
        aesthetics_section = (
            f'\n### Visual Aesthetics\n'
            f'Dominant colors: {context.get("dominant_colors", "N/A")}\n'
            f'Color temperature: {context.get("color_temperature", "N/A")}\n'
            f'Brightness: {context.get("brightness", "N/A")}\n'
            f'Saturation: {context.get("saturation", "N/A")}\n'
        )

    ad_section = ""
    if context.get("is_ad"):
        ad_section = (
            f'SPONSORED CONTENT DETECTED\n'
            f'Ad type: {context.get("ad_type", "unknown")}'
        )
    else:
        ad_section = "Organic content (no sponsorship detected)"

    participant_section = ""
    if context.get("participant_profile_summary"):
        participant_section = (
            f'\n### Participant Context\n'
            f'Participant\'s algorithmic profile (abbreviated): '
            f'{context["participant_profile_summary"]}\n'
        )

    session_context_section = ""
    if context.get("session_previous_reels"):
        lines = ["\n### Session Context (previous reels in this scroll)"]
        for prev in context["session_previous_reels"]:
            lines.append(
                f'Reel {prev["index"]}: [{prev["content_layer"]}] '
                f'[{prev["affective_register"]}] {prev["structural_function"]}'
            )
        session_context_section = "\n".join(lines) + "\n"

    return USER_TEMPLATE.format(
        platform=context.get("platform", "instagram"),
        reel_index=context.get("reel_index", "?"),
        total_reels=context.get("total_reels", "?"),
        session_timestamp=context.get("session_timestamp", "unknown"),
        clip_tags=context.get("clip_tags", "none"),
        clip_top_categories=context.get("clip_top_categories", "none"),
        similarity_to_session_mean=context.get("similarity_to_session_mean", "N/A"),
        transcript_section=transcript_section,
        ocr_section=ocr_section,
        dwell_time_sec=context.get("dwell_time_sec", 0),
        session_avg_dwell=context.get("session_avg_dwell", 0),
        like_count_line=like_count_line,
        skipped=context.get("skipped", "no"),
        rewatched=context.get("rewatched", "no"),
        audio_mood_section=audio_mood_section,
        audio_fingerprint_section=audio_fingerprint_section,
        aesthetics_section=aesthetics_section,
        ad_section=ad_section,
        participant_section=participant_section,
        session_context_section=session_context_section,
    )


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

REQUIRED_FIELDS = [
    "surface_description", "structural_function", "interpretive_reading",
    "ideological_operations", "affective_register", "identity_sorting",
    "irony_sincerity", "platform_function", "content_layer", "confidence",
]

OPTIONAL_FIELDS = {
    "capital_logic": None,
    "theoretical_resonances": [],
    "secondary_layers": [],
    "engagement_anomaly": None,
}

VALID_AFFECTS = {
    "devotional", "aspirational", "anxious", "ludic", "melancholic",
    "satirical", "promotional", "erotic", "confrontational", "contemplative",
    "ecstatic", "nostalgic", "indifferent", "aggressive",
}

VALID_IRONY = {"ironic", "sincere", "collapsed", "strategic_ambiguity"}


def parse_annotation(raw_response: str) -> dict:
    """Parse LLM response into validated annotation dict.

    Handles:
    - JSON wrapped in markdown code fences (strip them)
    - Missing optional fields (fill with None/defaults)
    - Type validation on required fields
    - Confidence clamping to 0.0-1.0

    Raises AnnotationParseError if response is not valid JSON
    after cleaning, with the raw response preserved for debugging.
    """
    text = raw_response.strip()

    # Strip markdown code fences
    if text.startswith("```"):
        # Remove opening fence (```json or ```)
        text = re.sub(r'^```(?:json)?\s*\n?', '', text)
        # Remove closing fence
        text = re.sub(r'\n?```\s*$', '', text)
        text = text.strip()

    # Attempt JSON parse
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        # Try to find JSON object within the response
        match = re.search(r'\{[\s\S]*\}', text)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                raise AnnotationParseError(
                    f"Could not parse JSON from LLM response: {e}",
                    raw_response,
                )
        else:
            raise AnnotationParseError(
                f"No JSON object found in LLM response: {e}",
                raw_response,
            )

    if not isinstance(data, dict):
        raise AnnotationParseError(
            f"Expected JSON object, got {type(data).__name__}",
            raw_response,
        )

    # Check required fields
    missing = [f for f in REQUIRED_FIELDS if f not in data]
    if missing:
        raise AnnotationParseError(
            f"Missing required fields: {', '.join(missing)}",
            raw_response,
        )

    # Fill optional fields with defaults
    for field, default in OPTIONAL_FIELDS.items():
        if field not in data or data[field] is None:
            data[field] = default

    # Type validation
    if not isinstance(data["ideological_operations"], list):
        data["ideological_operations"] = [data["ideological_operations"]]

    if not isinstance(data["identity_sorting"], dict):
        data["identity_sorting"] = {
            "implied_audience": str(data["identity_sorting"]),
            "identity_performed": "unknown",
            "hierarchies_reproduced": "unknown",
        }

    if not isinstance(data.get("theoretical_resonances"), list):
        data["theoretical_resonances"] = []

    if not isinstance(data.get("secondary_layers"), list):
        data["secondary_layers"] = []

    # Confidence clamping
    try:
        data["confidence"] = max(0.0, min(1.0, float(data["confidence"])))
    except (ValueError, TypeError):
        data["confidence"] = 0.5

    # Normalize affective_register
    if data.get("affective_register"):
        data["affective_register"] = data["affective_register"].lower().strip()

    # Normalize irony_sincerity
    if data.get("irony_sincerity"):
        data["irony_sincerity"] = data["irony_sincerity"].lower().strip()

    return data


# ---------------------------------------------------------------------------
# Core annotation functions
# ---------------------------------------------------------------------------

def annotate_reel(
    conn,
    reel_id: int,
    session_id: int,
    model: str = "ollama:llama3.1:70b",
    include_session_context: bool = True,
    send_frames: bool = False,
    force: bool = False,
) -> dict:
    """Core function: annotate a single reel.

    1. Check if annotation already exists (skip unless --force)
    2. Build enrichment context
    3. Render prompt
    4. Call LLM (route to Ollama or API based on model prefix)
    5. Parse response
    6. Store in reel_annotations table
    7. Return parsed annotation dict
    """
    from mirror.db.models import get_reel_annotation, add_reel_annotation

    # Skip if already annotated (unless force)
    if not force:
        existing = get_reel_annotation(conn, reel_id, model_used=model,
                                       annotation_version=PROMPT_VERSION)
        if existing:
            logger.info(f"Reel {reel_id} already annotated with {model} {PROMPT_VERSION}, skipping")
            return existing

    # Build context
    context = build_reel_context(conn, reel_id, session_id,
                                 include_session_context=include_session_context)

    # Render prompt
    user_prompt = render_prompt(context)

    # Optional frame inclusion
    frame_path = None
    if send_frames and context.get("thumbnail_path"):
        fp = Path(context["thumbnail_path"])
        if fp.exists():
            frame_path = fp

    # Call LLM
    raw_response = _call_llm(SYSTEM_PROMPT, user_prompt, model, frame_path=frame_path)

    # Parse response
    annotation = parse_annotation(raw_response)

    # Store
    add_reel_annotation(
        conn, reel_id, model_used=model, annotation_version=PROMPT_VERSION,
        annotation=annotation, raw_response=raw_response,
    )

    return annotation


def annotate_session(
    conn,
    session_id: int,
    model: str = "ollama:llama3.1:70b",
    send_frames: bool = False,
    force: bool = False,
) -> list[dict]:
    """Annotate all reels in a session sequentially.

    Passes lightweight session context to each subsequent reel so the
    LLM can read the session as an accumulating object. Specifically,
    for each previously annotated reel, pass ONLY:
      - content_layer (str)
      - affective_register (str)
      - structural_function (one sentence)

    Do NOT pass the full interpretive_reading — it blows up context
    windows on 50-reel sessions and biases later readings toward the
    framing of earlier ones.

    Uses Rich progress bar. Error isolation per reel (one failure
    doesn't crash the session).
    """
    from mirror.db.models import get_session_reels

    reels = get_session_reels(conn, session_id)
    if not reels:
        console.print(f"[yellow]No reels found for session {session_id}.[/yellow]")
        return []

    console.print(
        f"\n[bold green]Mirror[/bold green] Interpretive Annotation — "
        f"session {session_id} ({len(reels)} reels)"
    )
    console.print(f"  Model: {model}")
    console.print(f"  Prompt version: {PROMPT_VERSION}")

    results = []
    errors = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Annotating reels...", total=len(reels))

        for reel in reels:
            reel_id = reel["id"]
            reel_idx = reel.get("reel_index", 0)
            progress.update(task, description=f"Reel {reel_idx + 1}/{len(reels)}")

            try:
                annotation = annotate_reel(
                    conn, reel_id, session_id, model=model,
                    include_session_context=True,
                    send_frames=send_frames, force=force,
                )
                results.append(annotation)
                # Commit after each reel so session context accumulates
                conn.commit()

            except AnnotationParseError as e:
                errors += 1
                logger.error(f"Parse error on reel {reel_id}: {e}")
                console.print(f"  [red]Reel {reel_idx + 1}: parse error — {e}[/red]")
                results.append(None)

            except Exception as e:
                errors += 1
                logger.error(f"Error annotating reel {reel_id}: {e}")
                console.print(f"  [red]Reel {reel_idx + 1}: {e}[/red]")
                results.append(None)

            progress.advance(task)

    # Summary
    successful = sum(1 for r in results if r is not None)
    console.print(
        f"\n[bold green]Annotation complete.[/bold green] "
        f"{successful}/{len(reels)} reels annotated"
        f"{f', {errors} errors' if errors else ''}."
    )

    # Layer distribution
    layers = [r.get("content_layer", "unknown") for r in results if r]
    if layers:
        from collections import Counter
        layer_counts = Counter(layers)
        console.print("\n  [bold]Layer distribution:[/bold]")
        for layer, count in layer_counts.most_common():
            console.print(f"    {layer}: {count}")

    # Affective arc
    affects = [r.get("affective_register", "?") for r in results if r]
    if affects:
        console.print(f"\n  [bold]Affective arc:[/bold] {' → '.join(affects)}")

    console.print(
        "\n  Run [bold]mirror interpret review --session "
        f"{session_id}[/bold] to review annotations."
    )

    return results


def annotate_all_sessions(
    conn,
    participant_id: Optional[str] = None,
    model: str = "ollama:llama3.1:70b",
    send_frames: bool = False,
    force: bool = False,
) -> None:
    """Batch annotate. Iterates sessions, calls annotate_session for each."""
    from mirror.db.models import get_all_sessions

    sessions = get_all_sessions(conn, participant_id)

    if not sessions:
        who = f" for {participant_id}" if participant_id else ""
        console.print(f"[yellow]No sessions found{who}.[/yellow]")
        return

    console.print(
        f"\n[bold green]Mirror[/bold green] Batch Interpretive Annotation"
    )
    if participant_id:
        console.print(f"  Participant: {participant_id}")
    console.print(f"  Sessions: {len(sessions)}")
    console.print(f"  Model: {model}")

    for session in sessions:
        sid = session["id"]
        annotate_session(conn, sid, model=model, send_frames=send_frames, force=force)
        # Free memory between sessions
        gc.collect()

    console.print(f"\n[bold green]All sessions annotated.[/bold green]")


# ---------------------------------------------------------------------------
# LLM backend routing
# ---------------------------------------------------------------------------

def _call_llm(
    system_prompt: str,
    user_prompt: str,
    model: str,
    frame_path: Optional[Path] = None,
) -> str:
    """Route to appropriate LLM backend based on model string prefix.

    "ollama:*"   → local Ollama API (http://localhost:11434)
    "claude-*"   → Anthropic API (requires ANTHROPIC_API_KEY env var)
    "gpt-*"      → OpenAI API (requires OPENAI_API_KEY env var)

    Returns raw response text. Caller handles parsing.
    """
    if model.startswith("ollama:"):
        return _call_ollama(system_prompt, user_prompt, model, frame_path=frame_path)
    elif model.startswith("claude-") or model.startswith("claude_"):
        return _call_anthropic(system_prompt, user_prompt, model, frame_path=frame_path)
    elif model.startswith("gpt-"):
        return _call_openai(system_prompt, user_prompt, model, frame_path=frame_path)
    else:
        raise ValueError(
            f"Unknown model prefix: {model}. "
            f"Use 'ollama:<name>', 'claude-<model>', or 'gpt-<model>'."
        )


def _call_ollama(
    system: str, user: str, model_name: str,
    frame_path: Optional[Path] = None,
) -> str:
    """Call local Ollama instance.

    Strips "ollama:" prefix from model string.
    Uses requests library (no extra dependency).
    Timeout: 120s for large models, 60s for small.
    """
    import requests

    name = model_name.removeprefix("ollama:")
    url = "http://localhost:11434/api/chat"

    # Determine timeout based on model size
    timeout = 120 if any(s in name for s in ["70b", "72b", "65b", "34b"]) else 60

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    # Include image for vision models
    if frame_path and frame_path.exists():
        image_data = base64.b64encode(frame_path.read_bytes()).decode("utf-8")
        messages[-1]["images"] = [image_data]

    payload = {
        "model": name,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.3,
            "num_predict": 2048,
        },
    }

    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return data["message"]["content"]
    except requests.ConnectionError:
        raise RuntimeError(
            f"Cannot connect to Ollama at {url}. "
            "Is Ollama running? Start with: ollama serve"
        )
    except requests.Timeout:
        raise RuntimeError(
            f"Ollama request timed out after {timeout}s. "
            f"Model {name} may be too large for this hardware."
        )
    except Exception as e:
        raise RuntimeError(f"Ollama API error: {e}")


def _call_anthropic(
    system: str, user: str, model_name: str,
    frame_path: Optional[Path] = None,
) -> str:
    """Call Anthropic API.

    Lazy-loads anthropic client on first call.
    max_tokens: 2048 (annotations are structured, not long).
    temperature: 0.3 (analytical consistency, not creative variance).
    """
    global _anthropic_client

    if _anthropic_client is None:
        try:
            import anthropic
            _anthropic_client = anthropic.Anthropic()
        except ImportError:
            raise RuntimeError(
                "anthropic package not installed. "
                'Install with: pip install -e ".[api]"'
            )

    # Build message content
    content = []

    # Include image if provided
    if frame_path and frame_path.exists():
        image_data = base64.b64encode(frame_path.read_bytes()).decode("utf-8")
        suffix = frame_path.suffix.lower()
        media_type = {
            ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".png": "image/png", ".gif": "image/gif",
            ".webp": "image/webp",
        }.get(suffix, "image/jpeg")
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": image_data,
            },
        })

    content.append({"type": "text", "text": user})

    response = _anthropic_client.messages.create(
        model=model_name,
        max_tokens=2048,
        temperature=0.3,
        system=system,
        messages=[{"role": "user", "content": content}],
    )

    return response.content[0].text


def _call_openai(
    system: str, user: str, model_name: str,
    frame_path: Optional[Path] = None,
) -> str:
    """Call OpenAI API.

    Lazy-loads openai client on first call.
    """
    try:
        import openai
    except ImportError:
        raise RuntimeError(
            "openai package not installed. "
            "Install with: pip install openai"
        )

    client = openai.OpenAI()

    messages = [
        {"role": "system", "content": system},
    ]

    # Build user message content
    user_content = []
    if frame_path and frame_path.exists():
        image_data = base64.b64encode(frame_path.read_bytes()).decode("utf-8")
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
        })
    user_content.append({"type": "text", "text": user})

    messages.append({"role": "user", "content": user_content})

    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        max_tokens=2048,
        temperature=0.3,
    )

    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Utility: get session annotations for synthesize.py
# ---------------------------------------------------------------------------

def get_session_annotations_for_synthesis(conn, session_id: int) -> list[dict]:
    """Return all annotations for a session, ordered by reel_index.

    Each dict includes the full annotation + enrichment context.
    This is what synthesize.py consumes to produce the Scroll Diagnostic.
    """
    from mirror.db.models import get_session_annotations
    return get_session_annotations(conn, session_id)
