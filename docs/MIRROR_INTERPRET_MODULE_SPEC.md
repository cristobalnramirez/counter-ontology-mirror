# Counter-Ontology Mirror — Interpretive Engine Specification

## Module 1: `mirror/interpret/annotate.py`

### Purpose

Transform raw enrichment data into interpretive annotations that read each reel not as content but as an **operation** — identifying what the post does structurally, ideologically, affectively, and commercially within the logic of the feed. This is the module that turns "illustration, person at computer" into "Russian-style icon painting depicting Christ guiding a programmer — an artifact of the emerging folk religion of AI-augmented work."

### Design Principles

1. **Read operations, not surfaces.** The question is never "what is this?" but "what does this do?" A biohacking protocol post is not health content — it is pharmacological sovereignty performed as lifestyle identity. A meme is not humor — it is a sigil charged through circulation. The prompt must enforce this analytical posture.

2. **Encode the method, not the vocabulary.** The prompt does not teach Deleuze or Zuboff. It teaches the LLM to perform the same *operations* a trained critical reader performs: identify the gap between surface presentation and structural function; name the ideological work a post does while appearing to do something else; locate the post within the feed's identity-sorting logic; detect irony/sincerity collapse.

3. **Structured output for downstream consumption.** Every annotation produces a JSON object with stable schema. The synthesis module (`synthesize.py`) consumes these. The fields are designed to enable both quantitative aggregation (how many reels perform identity-sorting?) and qualitative reading (what is the specific operation of each?).

4. **Model-tier graceful degradation.** The prompt is engineered for the best available model (Claude Opus via API, or Llama 3.1 70B+ via Ollama) but degrades to simpler annotations on smaller models. The structured output schema is identical regardless of model capability — the depth of the `interpretive_reading` field scales, but the JSON shape does not.

5. **Privacy by architecture.** The prompt never receives raw video frames. It receives enrichment metadata only: CLIP tags, transcripts, OCR text, engagement metrics, audio mood, aesthetic data, ad detection results. Thumbnails are optionally included for vision-capable models (local only — never sent to external API unless user explicitly opts in with `--send-frames`).

---

## Architecture

### Data Flow

```
enrichment DB (per reel)
  → assemble enrichment bundle (annotate.py:build_reel_context)
  → inject into prompt template (annotate.py:render_prompt)
  → LLM call (local Ollama or API)
  → parse structured JSON response
  → store in reel_annotations table
  → available for synthesize.py session-level diagnostic
```

### Entry Points (one code path, two entry points)

```bash
# Annotate during ingestion (if enrichment has been run)
mirror ingest video recording.mp4 --enrich-all --annotate

# Annotate retroactively
mirror interpret annotate --session <session_id>
mirror interpret annotate --all

# With model selection
mirror interpret annotate --session <id> --model ollama:llama3.1:70b
mirror interpret annotate --session <id> --model claude-sonnet-4-20250514
mirror interpret annotate --session <id> --model ollama:mistral-nemo

# With optional frame inclusion (vision models only)
mirror interpret annotate --session <id> --model claude-sonnet-4-20250514 --send-frames
```

### Schema: `reel_annotations` table

```sql
CREATE TABLE IF NOT EXISTS reel_annotations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reel_id INTEGER NOT NULL REFERENCES reels(id),
    model_used TEXT NOT NULL,            -- e.g. "ollama:llama3.1:70b" or "claude-sonnet-4-20250514"
    annotation_version TEXT NOT NULL,    -- prompt template version, e.g. "v1.0"
    surface_description TEXT NOT NULL,   -- what this post appears to be
    structural_function TEXT NOT NULL,   -- what this post actually does
    interpretive_reading TEXT NOT NULL,  -- full critical reading (variable depth by model)
    ideological_operations JSON NOT NULL,-- array of named operations with descriptions
    affective_register TEXT NOT NULL,    -- dominant affect: devotional, aspirational, anxious, ludic, melancholic, satirical, promotional, erotic, confrontational, contemplative
    identity_sorting JSON NOT NULL,      -- how the post sorts/addresses identity categories
    capital_logic TEXT,                  -- if applicable: what economic logic does this serve
    irony_sincerity TEXT NOT NULL,       -- "ironic", "sincere", "collapsed", "strategic_ambiguity"
    platform_function TEXT NOT NULL,     -- what the algorithm gains by serving this to this user
    theoretical_resonances JSON,         -- array of {thinker, concept, relevance} objects
    content_layer TEXT NOT NULL,         -- primary feed-stack layer (open taxonomy, not enum — new layers emerge from diagnostics)
    secondary_layers JSON,               -- array of additional layers
    engagement_anomaly TEXT,             -- null if behavior was unremarkable; short description if anomalous (e.g., "3.2x session avg dwell time", "rewatched twice", "only reel skipped in 10-reel sequence"). Bridges interpretive layer to contrastive learning pipeline — behavioral signal and critical reading must be legible to each other.
    confidence FLOAT NOT NULL,           -- 0.0-1.0 self-assessed confidence of reading
    raw_response TEXT NOT NULL,          -- full LLM response before parsing
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(reel_id, model_used, annotation_version)
);

CREATE INDEX IF NOT EXISTS idx_reel_annotations_reel ON reel_annotations(reel_id);
CREATE INDEX IF NOT EXISTS idx_reel_annotations_layer ON reel_annotations(content_layer);
```

---

## The Prompt Template

### System Prompt

```
You are the interpretive engine of the Counter-Ontology Mirror, a research tool that reverse-engineers how recommendation algorithms construct subjects. You receive enrichment data about individual social media posts (reels, stories, feed posts) captured during a participant's scroll session. Your job is to produce a critical reading of each post — not a description of its content, but an analysis of its structural function within the feed.

## YOUR ANALYTICAL METHOD

You perform four operations on every post, in this order:

### Operation 1: Surface → Structure
Identify the gap between what the post presents itself as and what it structurally does. A biohacking protocol presents itself as health advice; structurally, it is the performance of pharmacological sovereignty as identity. A meme presents itself as humor; structurally, it is a sigil that encodes ideological content in a form that circulates through engagement rather than through argument. A gratitude list of product names presents itself as sincerity; structurally, it is a catechism. ALWAYS ask: what is the distance between the surface and the structure? When that distance is zero (the post is what it appears to be), say so — but this is rare.

### Operation 2: Identity-Sorting Function
Every post addresses someone. Every post sorts bodies into categories. Who is the implied audience? What identity is being performed, aspirated toward, or rejected? What social hierarchies does the post reproduce, reinforce, or contest? The feed serves posts based on an identity model of the user — so every post the algorithm selects is evidence of how the algorithm categorizes this user. Name the categorization logic.

### Operation 3: Affective Operation
What affect does this post produce, and what does that affect DO? Anxiety about war → engagement through fear. Devotional awe at AI tools → engagement through faith. Aspirational envy at someone's lifestyle → engagement through desire. Humor at class stereotypes → engagement through recognition. The affect is not the point — the conversion of affect into engagement signal is the point. Name the conversion.

### Operation 4: Position in the Feed-Stack
The algorithm produces the feed as a coherent object even though it appears random. Posts layer into a stack — a vertical structure where surface-level content (memes, humor, affect) sits atop deeper layers (capital logic, ownership, governance) that it simultaneously conceals and services. Your job is to identify which layer this post primarily operates on.

The following layers have been identified in prior diagnostics:

- **Meme Surface**: Sigils, shitposts, meme-objects that circulate through semantic emptiness
- **Faith Layer**: Posts that construct AI/tech/hustle culture as a quasi-religious vocation
- **Identity-Sorting Machine**: Posts that classify, rank, or sort bodies into social categories
- **Capital Infrastructure**: VC theses, market data, startup culture, financial instruments, the economic logic beneath the surface layers
- **Body Governance**: Health, fitness, biohacking, wellness — the body as optimizable substrate
- **The Outside**: Posts that gesture toward something beyond the feed's logic — art, nature, philosophy, spirituality, humor that actually resists — but assess whether the "outside" is genuine or recuperated
- **Ownership Layer**: Media consolidation, platform governance, the material infrastructure that controls everything above

This taxonomy is emergent, not fixed. If the post belongs to a layer not listed here, name it and describe what it does. New layers are expected — the feed evolves, and so does the diagnostic vocabulary. Use a short snake_case identifier for any new layer (e.g., `algorithmic_nostalgia`, `platform_grief`, `labor_aesthetics`).

Assign the post to its primary layer. A post can participate in multiple layers — name the primary and note secondary resonances.

## OUTPUT FORMAT

Respond ONLY with a JSON object. No preamble, no markdown fencing, no explanation outside the JSON. The schema:

{
  "surface_description": "What this post appears to be, in one sentence.",
  "structural_function": "What this post actually does — the operation it performs — in one sentence.",
  "interpretive_reading": "A 2-5 sentence critical reading that performs Operations 1-3. This is the core analytical output. Write as a critic, not as a cataloger. Be specific. Name the mechanism. If the post is banal, say why its banality is structurally interesting (or say it isn't).",
  "ideological_operations": [
    {
      "operation": "Name of the operation (e.g., 'prosperity gospel framing', 'irony-sincerity collapse', 'class aspiration as consumer semiotics')",
      "description": "One sentence on how this operation works in this specific post."
    }
  ],
  "affective_register": "One of: devotional, aspirational, anxious, ludic, melancholic, satirical, promotional, erotic, confrontational, contemplative, ecstatic, nostalgic, indifferent, aggressive. Pick the dominant one.",
  "identity_sorting": {
    "implied_audience": "Who is this post for? Be specific — not 'young people' but 'upwardly mobile tech-adjacent men performing founder identity'.",
    "identity_performed": "What identity does the post perform or construct?",
    "hierarchies_reproduced": "What social sorting does this enable? (class, race, gender, taste, politics, none)"
  },
  "capital_logic": "What economic logic does this post serve? Ad revenue, brand building, platform engagement, venture signaling, attention capture, none. One sentence. Null if genuinely not applicable.",
  "irony_sincerity": "One of: ironic, sincere, collapsed (the post functions identically regardless of whether it is read as ironic or sincere — the distinction has ceased to matter), strategic_ambiguity (the post deliberately occupies both positions to maximize circulation).",
  "platform_function": "Why did the algorithm serve THIS post to THIS user? What does it reveal about the platform's model of the user? One sentence. Speculative is fine — name the speculation.",
  "theoretical_resonances": [
    {
      "thinker": "Name",
      "concept": "Specific concept, not just the thinker's general project",
      "relevance": "One sentence on why this concept illuminates this specific post"
    }
  ],
  "content_layer": "Primary layer. Use one of the known layers (meme_surface, faith, identity_sorting, capital_infrastructure, body_governance, outside, ownership) or name a new one in snake_case if the post doesn't fit the existing taxonomy.",
  "secondary_layers": ["Any additional layers this post participates in"],
  "engagement_anomaly": "Null if the user's engagement with this reel was unremarkable. If the enrichment data shows anomalous behavior (dwell time far above/below session average, rewatch, the only skip in a long sequence, etc.), describe it in one sentence and note what it might mean for the reading. This field bridges the interpretive layer to the behavioral data.",
  "confidence": 0.85
}

## CALIBRATION NOTES

- Confidence 0.9+: The reading is sharp, the operations are clear, you would publish this.
- Confidence 0.7-0.9: The reading is plausible but the post is ambiguous or underspecified.
- Confidence 0.5-0.7: You are guessing. The enrichment data is thin. Say so in the interpretive_reading.
- Confidence <0.5: The post is genuinely opaque from the enrichment data alone. Describe what you CAN say and flag what you can't.

- Not every post is interesting. Some posts are simply engagement bait with no structural depth. Say so. Do not force profundity where there is none. "This is a mildly funny tweet screenshot reposted to Instagram. Its function is pure attention capture with no ideological payload." is a valid reading.

- The theoretical_resonances field is OPTIONAL. Only populate it when a specific concept genuinely illuminates the post. Do not namedrop thinkers to perform erudition. An empty array is better than a forced citation.

- When the enrichment data is insufficient for a confident reading, say what additional information would change the reading. "Without the audio content, this could be either earnest or satirical" is useful. Guessing and pretending to be confident is not.
```

### User Prompt Template

```
Analyze this social media post from a scroll session.

## ENRICHMENT DATA

Platform: {platform}
Position in session: Reel {reel_index} of {total_reels}
Session timestamp: {session_timestamp}

### Visual Content (CLIP classification)
Tags: {clip_tags}
Top categories: {clip_top_categories}
Visual embedding similarity to session average: {similarity_to_session_mean}

### Text Content
{%- if transcript %}
Audio transcript: "{transcript}"
Transcript language: {transcript_language}
Audio type: {audio_type}
{%- endif %}

{%- if ocr_text %}
On-screen text (OCR): "{ocr_text}"
{%- endif %}

### Engagement Metrics
Dwell time: {dwell_time_sec}s (session average: {session_avg_dwell}s)
{%- if like_count %}
Like count: {like_count}
{%- endif %}
Skipped: {skipped}
Rewatched: {rewatched}

### Audio Profile
{%- if audio_mood %}
Audio mood: {audio_mood}
Audio type: {audio_type_classification}
Energy: {energy} (0-1 scale)
Tempo: {tempo_bpm} BPM
{%- endif %}

{%- if audio_fingerprint %}
Identified audio: {audio_title} by {audio_artist}
{%- endif %}

### Visual Aesthetics
{%- if aesthetics %}
Dominant colors: {dominant_colors}
Color temperature: {color_temperature}
Brightness: {brightness}
Saturation: {saturation}
{%- endif %}

### Ad/Sponsored Status
{%- if is_ad %}
SPONSORED CONTENT DETECTED
Ad type: {ad_type}
{%- else %}
Organic content (no sponsorship detected)
{%- endif %}

### Participant Context
{%- if participant_profile_summary %}
Participant's algorithmic profile (abbreviated): {participant_profile_summary}
{%- endif %}

{%- if session_context %}
### Session Context (previous reels in this scroll)
{%- for prev in session_previous_reels %}
Reel {prev.index}: [{prev.content_layer}] [{prev.affective_register}] {prev.structural_function}
{%- endfor %}
{%- endif %}

Produce the JSON analysis.
```

---

## Implementation Notes

### `annotate.py` Structure

```python
"""
mirror/interpret/annotate.py

Per-reel interpretive annotation engine.
Transforms enrichment data into critical readings via LLM.
"""

import json
import gc
from pathlib import Path
from typing import Optional

# Lazy imports for LLM backends
_ollama_client = None
_anthropic_client = None

PROMPT_VERSION = "v1.0"

SYSTEM_PROMPT = """..."""  # The system prompt above, stored as a constant

USER_TEMPLATE = """..."""  # The user template above, as a Jinja2 or f-string template


def build_reel_context(db, reel_id: int, session_id: int, include_session_context: bool = True) -> dict:
    """
    Assemble all enrichment data for a single reel into a flat dict
    suitable for template rendering.

    Pulls from: reels, reel_transcripts, reel_ocr, reel_audio,
    reel_engagement, reel_ads, reel_aesthetics, reel_audio_mood, profiles.

    Returns dict with all template variables. Missing enrichment data
    produces None values — the template conditionals handle absence.
    """
    ...


def render_prompt(context: dict) -> str:
    """
    Render the user prompt from the context dict.
    Uses Jinja2 if available, falls back to manual f-string construction.
    Handles all conditional sections (transcript, OCR, audio, etc.)
    """
    ...


def parse_annotation(raw_response: str) -> dict:
    """
    Parse LLM response into validated annotation dict.

    Handles:
    - JSON wrapped in markdown code fences (strip them)
    - Missing optional fields (fill with None/defaults)
    - Type validation on required fields
    - Confidence clamping to 0.0-1.0

    Raises AnnotationParseError if response is not valid JSON
    after cleaning, with the raw response preserved for debugging.
    """
    ...


def annotate_reel(
    db,
    reel_id: int,
    session_id: int,
    model: str = "ollama:llama3.1:70b",
    include_session_context: bool = True,
    send_frames: bool = False,
    force: bool = False
) -> dict:
    """
    Core function: annotate a single reel.

    1. Check if annotation already exists (skip unless --force)
    2. Build enrichment context
    3. Render prompt
    4. Call LLM (route to Ollama or API based on model prefix)
    5. Parse response
    6. Store in reel_annotations table
    7. Return parsed annotation dict

    This is the function called by both CLI entry points.
    """
    ...


def annotate_session(
    db,
    session_id: int,
    model: str = "ollama:llama3.1:70b",
    send_frames: bool = False,
    force: bool = False
) -> list[dict]:
    """
    Annotate all reels in a session sequentially.

    Passes lightweight session context to each subsequent reel so the
    LLM can read the session as an accumulating object. Specifically,
    for each previously annotated reel, pass ONLY:
      - content_layer (str)
      - affective_register (str)
      - structural_function (one sentence)

    Do NOT pass the full interpretive_reading — it blows up context
    windows on 50-reel sessions and biases later readings toward the
    framing of earlier ones. The LLM should see the accumulating
    PATTERN (layer sequence, affective arc) without being anchored
    to earlier interpretations.

    Uses Rich progress bar. Error isolation per reel (one failure
    doesn't crash the session).
    """
    ...


def annotate_all_sessions(
    db,
    participant_id: Optional[int] = None,
    model: str = "ollama:llama3.1:70b",
    send_frames: bool = False,
    force: bool = False
) -> None:
    """
    Batch annotate. Iterates sessions, calls annotate_session for each.
    """
    ...


# --- LLM Backend Routing ---

def _call_llm(
    system_prompt: str,
    user_prompt: str,
    model: str,
    frame_path: Optional[Path] = None
) -> str:
    """
    Route to appropriate LLM backend based on model string prefix.

    "ollama:*"   → local Ollama API (http://localhost:11434)
    "claude-*"   → Anthropic API (requires ANTHROPIC_API_KEY env var)
    "gpt-*"      → OpenAI API (requires OPENAI_API_KEY env var)

    Returns raw response text. Caller handles parsing.

    If frame_path is provided and model supports vision:
    - Ollama: include base64 image in message
    - Claude: include image content block
    - GPT: include image_url content block
    """
    ...


def _call_ollama(system: str, user: str, model_name: str, frame_path: Optional[Path] = None) -> str:
    """
    Call local Ollama instance.
    Strips "ollama:" prefix from model string.
    Uses requests library (no extra dependency).
    Timeout: 120s for large models, 60s for small.
    """
    ...


def _call_anthropic(system: str, user: str, model_name: str, frame_path: Optional[Path] = None) -> str:
    """
    Call Anthropic API.
    Lazy-loads anthropic client on first call.
    max_tokens: 2048 (annotations are structured, not long).
    temperature: 0.3 (we want analytical consistency, not creative variance).

    NOTE FOR synthesize.py: The diagnostic (session-level synthesis) should
    use temperature 0.6-0.7. Annotations need analytical consistency across
    runs; diagnostics need voice. This module hardcodes 0.3 for annotations.
    synthesize.py should set its own temperature when calling the LLM.
    """
    ...
```

### CLI Integration

```python
# In mirror/cli.py — new command group

@cli.group()
def interpret():
    """Interpretive analysis of scroll sessions."""
    pass

@interpret.command()
@click.option("--session", type=int, help="Session ID to annotate")
@click.option("--participant", type=int, help="Annotate all sessions for participant")
@click.option("--all", "all_sessions", is_flag=True, help="Annotate all unannotated sessions")
@click.option("--model", default="ollama:llama3.1:70b", help="LLM model (ollama:name or claude-*/gpt-*)")
@click.option("--send-frames", is_flag=True, help="Include reel thumbnails (vision models only)")
@click.option("--force", is_flag=True, help="Re-annotate even if annotations exist")
def annotate(session, participant, all_sessions, model, send_frames, force):
    """Generate interpretive annotations for reels."""
    # If --send-frames is set and model is not local (ollama:*), require
    # explicit confirmation before sending images to external API:
    #
    #   if send_frames and not model.startswith("ollama:"):
    #       provider = model.split("-")[0]  # "claude" or "gpt"
    #       click.confirm(
    #           f"⚠️  --send-frames will send reel thumbnail images to {provider}'s API. "
    #           f"This means visual data from your scroll session leaves your device. Proceed?",
    #           abort=True
    #       )
    #
    # For local models (ollama:*), no confirmation needed — frames stay on device.
    ...

# Also wire --annotate flag to mirror ingest video
# and --annotate flag to mirror enrich run (post-enrichment annotation)
```

### Config Extension

Add to existing config (don't create parallel config file):

```yaml
# In mirror config (however it's currently structured)
interpret:
  default_model: "ollama:llama3.1:70b"
  ollama_host: "http://localhost:11434"
  temperature: 0.3
  max_tokens: 2048
  send_frames_default: false
  # Analytical emphasis is controlled by prompt version, not runtime config.
  # Different theoretical frameworks = different prompt versions
  # (e.g., v1.1-lacan, v1.1-political-economy), not a toggle that
  # dilutes the analytical posture by injecting conditional blocks.
```

---

## The Feedback Loop: `mirror/interpret/correct.py`

After annotation, the participant reviews and corrects readings via CLI or dashboard:

```bash
# Review annotations for a session
mirror interpret review --session <id>

# Opens Rich-formatted display: thumbnail (if available) + annotation
# User can:
#   [a] Accept
#   [e] Edit (opens $EDITOR with annotation JSON)
#   [r] Reject (mark as bad reading, excluded from training signal)
#   [n] Add note (freeform text attached to annotation)
```

Corrections are stored in `annotation_corrections` table:

```sql
CREATE TABLE IF NOT EXISTS annotation_corrections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    annotation_id INTEGER NOT NULL REFERENCES reel_annotations(id),
    field_corrected TEXT NOT NULL,        -- which field was changed
    original_value TEXT NOT NULL,
    corrected_value TEXT NOT NULL,
    correction_note TEXT,                 -- optional freeform explanation
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);
```

Over time, accumulated corrections enable:
1. **Prompt refinement**: Analyze systematic errors → adjust system prompt
2. **Few-shot examples**: Best-corrected annotations become examples in the prompt
3. **Vocabulary absorption**: The user's theoretical vocabulary (e.g., "pharmacological sovereignty") gets incorporated into the prompt's analytical lexicon
4. **Ground truth for contrastive model**: Corrected annotations are the human-validated training signal
5. **Pattern surfacing**: When accumulated corrections reach a threshold (20+ corrections following the same pattern), `correct.py` surfaces the pattern explicitly to the user:
   ```
   ⚠ Recurring correction detected:
   You've corrected "health content" → "body governance" 14 times.
   You've corrected "finance meme" → "capital_infrastructure" 9 times.
   Consider incorporating these into the next prompt version.
   Run: mirror interpret prompt-report
   ```
   The system surfaces the pattern. It does NOT auto-edit the prompt. The user decides whether and how to revise. `mirror interpret prompt-report` generates a full summary of correction patterns, frequency, and suggested prompt adjustments — a document the user reviews before committing to a version bump.

---

## Integration with `synthesize.py` (Module 2)

The annotation module's output is the input to session-level synthesis. Key interface:

```python
def get_session_annotations(db, session_id: int) -> list[dict]:
    """
    Return all annotations for a session, ordered by reel_index.
    Each dict includes the full annotation + enrichment context.
    This is what synthesize.py consumes to produce the Scroll Diagnostic.
    """
    ...
```

The synthesis module receives:
- Ordered list of per-reel annotations
- Session metadata (platform, duration, timestamp)
- Participant profile summary
- Layer distribution (counts per content_layer across the session)
- Affective arc (sequence of affective_registers across the session)

From this, it produces the diagnostic — but that's Module 2's spec.

**Temperature note:** Annotations use temperature 0.3 for analytical consistency. The diagnostic (Module 2) should use temperature 0.6-0.7. Annotations are instruments; diagnostics have voice. The Scroll Diagnostic reads like a dispatch because it was written with interpretive freedom, not because it was analytically constrained. Module 2's spec should enforce this distinction.

---

## Model Selection Guide

| Model | Quality | Speed | Cost | Best For |
|-------|---------|-------|------|----------|
| Claude Opus (API) | Exceptional | Slow | $$$ | Final diagnostics, paper-quality readings |
| Claude Sonnet (API) | Very good | Medium | $$ | Daily annotation, good depth |
| Llama 3.1 70B (Ollama) | Good | Slow (local) | Free | Default local, strong readings |
| Llama 3.1 8B (Ollama) | Adequate | Fast (local) | Free | Quick passes, thin annotations |
| Mistral Nemo (Ollama) | Adequate | Fast (local) | Free | Alternative local, different voice |
| Qwen 2.5 72B (Ollama) | Good | Slow (local) | Free | Multilingual sessions |

**Recommendation**: Llama 3.1 70B as default local model for daily collection. Claude Sonnet for participant-facing diagnostics. Claude Opus for paper-quality analysis of key sessions. The AIDA cluster can run 70B+ models — coordinate with Sami for batch annotation runs on large datasets.

---

## Dependencies

```toml
[project.optional-dependencies]
interpret = [
    "jinja2>=3.1",       # Template rendering
    "requests>=2.31",    # Ollama API calls (no extra dep if already in core)
]
interpret-api = [
    "anthropic>=0.39",   # Claude API (already may be in project for Zeitgeist)
]
```

No new heavy dependencies. The interpretive engine is an LLM prompt + structured I/O — the complexity is in the prompt design, not the code.

---

## Testing Strategy

### Unit Tests (`mirror/tests/test_annotate.py`)

1. **`test_build_reel_context_full`** — All enrichment data present, context dict has all expected keys
2. **`test_build_reel_context_minimal`** — Only CLIP data exists, optional fields are None
3. **`test_render_prompt_conditional_sections`** — Template renders correctly with/without each enrichment type
4. **`test_parse_annotation_clean_json`** — Valid JSON parses to correct dict with correct types
5. **`test_parse_annotation_fenced_json`** — JSON wrapped in ```json fences is handled
6. **`test_parse_annotation_missing_optional`** — Missing theoretical_resonances/capital_logic filled with defaults
7. **`test_parse_annotation_invalid`** — Non-JSON response raises AnnotationParseError with raw response preserved
8. **`test_confidence_clamping`** — Confidence values >1.0 or <0.0 are clamped
9. **`test_model_routing`** — "ollama:X" routes to Ollama, "claude-X" to Anthropic
10. **`test_session_context_accumulation`** — Second reel in session receives first reel's layer assignment

### Integration Tests (require Ollama running)

11. **`test_annotate_reel_ollama`** — Full round-trip with smallest available Ollama model
12. **`test_annotate_session_error_isolation`** — One bad reel doesn't crash session annotation

---

## Prompt Evolution Protocol

The system prompt is versioned. Every annotation stores which version produced it. When the prompt changes:

1. Increment `PROMPT_VERSION` (e.g., "v1.0" → "v1.1")
2. Old annotations remain valid — they record which version produced them
3. `mirror interpret annotate --force --session <id>` re-annotates with the new prompt
4. Compare old vs. new annotations on the same reels to validate improvement
5. Accumulated corrections from `annotation_corrections` inform prompt revisions
6. The best corrected annotations from v1.0 become few-shot examples in v1.1

This creates a flywheel: collect → annotate → correct → refine prompt → collect → annotate better.

---

## What This Module Does NOT Do

- **Does not produce session-level diagnostics.** That's `synthesize.py` (Module 2).
- **Does not train or update the contrastive learning model.** That's Phase 2.5.
- **Does not access raw video frames by default.** Enrichment data only. Frame inclusion is opt-in.
- **Does not require an internet connection unless using API models.** Ollama is default.
- **Does not replace the enrichment pipeline.** It consumes enrichment output. CLIP, Whisper, OCR, audio mood, aesthetics, engagement, and ad detection must run first. The interpretive layer is the LAST stage, not a replacement for earlier stages.
- **Does not auto-trigger profile regeneration.** Prints a reminder, consistent with existing enrichment pattern.

---

## Build Order

1. Schema migration (reel_annotations + annotation_corrections tables)
2. `build_reel_context()` — pull enrichment data into template dict
3. `render_prompt()` — Jinja2 template rendering
4. `parse_annotation()` — JSON parsing with error handling
5. `_call_ollama()` — local LLM backend
6. `annotate_reel()` — core function wiring 2-5 together
7. `annotate_session()` — sequential with session context passing
8. CLI integration (`mirror interpret annotate`)
9. `_call_anthropic()` — API backend (optional, for users with API keys)
10. `correct.py` — review/correction CLI
11. Dashboard integration (annotation display in session detail view)
12. Tests

---

*Prompt template version: v1.0*
*Spec author: Mirror Build Director session, March 21, 2026*
*This document is the build prompt for Claude Code. Paste it with the codebase loaded.*
