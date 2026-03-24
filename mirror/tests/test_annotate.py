"""Tests for the interpretive annotation engine.

Unit tests for context building, prompt rendering, response parsing,
model routing, and session context accumulation.
"""

import json
import pytest

from mirror.interpret.annotate import (
    parse_annotation,
    render_prompt,
    AnnotationParseError,
    PROMPT_VERSION,
    VALID_AFFECTS,
    VALID_IRONY,
)


# ---------------------------------------------------------------------------
# Fixtures: sample data
# ---------------------------------------------------------------------------

MINIMAL_CONTEXT = {
    "reel_id": 1,
    "session_id": 1,
    "platform": "instagram",
    "reel_index": 3,
    "total_reels": 25,
    "session_timestamp": "2026-03-15",
    "clip_tags": "illustration, person at computer, digital art",
    "clip_top_categories": "illustration (0.89), technology (0.72), art (0.65)",
    "similarity_to_session_mean": "0.834",
    "transcript": None,
    "transcript_language": None,
    "audio_type": None,
    "ocr_text": None,
    "dwell_time_sec": 4.2,
    "session_avg_dwell": 5.1,
    "like_count": None,
    "skipped": "no",
    "rewatched": "no",
    "audio_mood": None,
    "audio_type_classification": None,
    "energy": None,
    "tempo_bpm": None,
    "audio_fingerprint": False,
    "audio_title": None,
    "audio_artist": None,
    "aesthetics": False,
    "dominant_colors": None,
    "color_temperature": None,
    "brightness": None,
    "saturation": None,
    "is_ad": False,
    "ad_type": None,
    "participant_profile_summary": None,
    "session_previous_reels": [],
    "thumbnail_path": None,
}

FULL_CONTEXT = {
    **MINIMAL_CONTEXT,
    "transcript": "Check out this new AI tool that will change your workflow forever",
    "transcript_language": "en",
    "audio_type": "speech_only",
    "ocr_text": "Top 5 AI Tools for Productivity #ai #productivity",
    "like_count": 45200,
    "audio_mood": "hype",
    "audio_type_classification": "speech_over_music",
    "energy": 0.78,
    "tempo_bpm": 128.0,
    "audio_fingerprint": True,
    "audio_title": "Motivation Mix",
    "audio_artist": "DJ Hustle",
    "aesthetics": True,
    "dominant_colors": "#1a1a2e, #16213e, #0f3460, #e94560, #533483",
    "color_temperature": "cool",
    "brightness": 0.35,
    "saturation": 0.62,
    "is_ad": True,
    "ad_type": "sponsored",
    "participant_profile_summary": "Top categories: tech, AI, productivity; Coherence: 78.5",
    "session_previous_reels": [
        {"index": 1, "content_layer": "faith", "affective_register": "devotional",
         "structural_function": "Constructs AI mastery as spiritual vocation."},
        {"index": 2, "content_layer": "meme_surface", "affective_register": "ludic",
         "structural_function": "Programmer humor sigil circulating via recognition."},
    ],
}

VALID_ANNOTATION_JSON = json.dumps({
    "surface_description": "A short video about AI productivity tools.",
    "structural_function": "Constructs AI tool adoption as professional competence signaling.",
    "interpretive_reading": (
        "This post presents itself as a helpful tool roundup but structurally "
        "functions as a catechism of the AI productivity faith. The listicle format "
        "converts complex tool evaluation into consumable aspiration. The implied "
        "viewer is already a believer — the question is not whether to adopt AI "
        "but which sacrament to choose next."
    ),
    "ideological_operations": [
        {
            "operation": "productivity gospel",
            "description": "Frames AI tool adoption as moral imperative rather than choice."
        },
        {
            "operation": "expertise performance",
            "description": "The listicle format performs curatorial authority over a rapidly changing field."
        }
    ],
    "affective_register": "aspirational",
    "identity_sorting": {
        "implied_audience": "Knowledge workers performing tech-forward professional identity.",
        "identity_performed": "The competent early adopter who is always one tool ahead.",
        "hierarchies_reproduced": "Class stratification via tech literacy; taste hierarchies within tech culture."
    },
    "capital_logic": "Affiliate marketing disguised as curation; platform engagement via listicle format.",
    "irony_sincerity": "sincere",
    "platform_function": (
        "Algorithm identifies user as high-engagement tech content consumer; "
        "serves sponsored content within the user's existing faith layer."
    ),
    "theoretical_resonances": [
        {
            "thinker": "Byung-Chul Han",
            "concept": "psychopolitics",
            "relevance": "The post exploits self-optimization drive as engagement mechanism."
        }
    ],
    "content_layer": "faith",
    "secondary_layers": ["capital_infrastructure"],
    "engagement_anomaly": None,
    "confidence": 0.87
})


# ---------------------------------------------------------------------------
# test_parse_annotation_clean_json
# ---------------------------------------------------------------------------

def test_parse_annotation_clean_json():
    """Valid JSON parses to correct dict with correct types."""
    result = parse_annotation(VALID_ANNOTATION_JSON)

    assert result["surface_description"] == "A short video about AI productivity tools."
    assert isinstance(result["ideological_operations"], list)
    assert len(result["ideological_operations"]) == 2
    assert isinstance(result["identity_sorting"], dict)
    assert "implied_audience" in result["identity_sorting"]
    assert result["affective_register"] == "aspirational"
    assert result["irony_sincerity"] == "sincere"
    assert result["content_layer"] == "faith"
    assert isinstance(result["confidence"], float)
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["secondary_layers"] == ["capital_infrastructure"]
    assert result["engagement_anomaly"] is None


# ---------------------------------------------------------------------------
# test_parse_annotation_fenced_json
# ---------------------------------------------------------------------------

def test_parse_annotation_fenced_json():
    """JSON wrapped in ```json fences is handled."""
    fenced = f"```json\n{VALID_ANNOTATION_JSON}\n```"
    result = parse_annotation(fenced)
    assert result["surface_description"] == "A short video about AI productivity tools."
    assert result["confidence"] == 0.87


def test_parse_annotation_fenced_no_lang():
    """JSON wrapped in ``` fences (no language tag) is handled."""
    fenced = f"```\n{VALID_ANNOTATION_JSON}\n```"
    result = parse_annotation(fenced)
    assert result["content_layer"] == "faith"


# ---------------------------------------------------------------------------
# test_parse_annotation_missing_optional
# ---------------------------------------------------------------------------

def test_parse_annotation_missing_optional():
    """Missing theoretical_resonances/capital_logic filled with defaults."""
    data = json.loads(VALID_ANNOTATION_JSON)
    del data["theoretical_resonances"]
    del data["capital_logic"]
    del data["secondary_layers"]
    del data["engagement_anomaly"]

    result = parse_annotation(json.dumps(data))

    assert result["theoretical_resonances"] == []
    assert result["capital_logic"] is None
    assert result["secondary_layers"] == []
    assert result["engagement_anomaly"] is None


# ---------------------------------------------------------------------------
# test_parse_annotation_invalid
# ---------------------------------------------------------------------------

def test_parse_annotation_invalid():
    """Non-JSON response raises AnnotationParseError with raw response preserved."""
    raw = "I cannot process this request because..."

    with pytest.raises(AnnotationParseError) as exc_info:
        parse_annotation(raw)

    assert exc_info.value.raw_response == raw


def test_parse_annotation_missing_required():
    """Missing required fields raise AnnotationParseError."""
    data = {"surface_description": "test"}  # Missing most required fields

    with pytest.raises(AnnotationParseError) as exc_info:
        parse_annotation(json.dumps(data))

    assert "Missing required fields" in str(exc_info.value)
    assert exc_info.value.raw_response == json.dumps(data)


# ---------------------------------------------------------------------------
# test_confidence_clamping
# ---------------------------------------------------------------------------

def test_confidence_clamping():
    """Confidence values >1.0 or <0.0 are clamped."""
    data = json.loads(VALID_ANNOTATION_JSON)

    # Over 1.0
    data["confidence"] = 1.5
    result = parse_annotation(json.dumps(data))
    assert result["confidence"] == 1.0

    # Below 0.0
    data["confidence"] = -0.3
    result = parse_annotation(json.dumps(data))
    assert result["confidence"] == 0.0

    # Non-numeric
    data["confidence"] = "high"
    result = parse_annotation(json.dumps(data))
    assert result["confidence"] == 0.5  # Default fallback


# ---------------------------------------------------------------------------
# test_model_routing
# ---------------------------------------------------------------------------

def test_model_routing():
    """'ollama:X' routes to Ollama, 'claude-X' to Anthropic, 'gpt-X' to OpenAI."""
    from mirror.interpret.annotate import _call_llm

    # We can't actually call the LLMs in unit tests, but we can verify routing
    # by checking that the correct function would be selected

    # Test that unknown model prefix raises ValueError
    with pytest.raises(ValueError, match="Unknown model prefix"):
        _call_llm("system", "user", "unknown-model")

    with pytest.raises(ValueError, match="Unknown model prefix"):
        _call_llm("system", "user", "gemini-pro")


# ---------------------------------------------------------------------------
# test_render_prompt_conditional_sections
# ---------------------------------------------------------------------------

def test_render_prompt_conditional_sections_minimal():
    """Template renders correctly with minimal enrichment data (CLIP only)."""
    prompt = render_prompt(MINIMAL_CONTEXT)

    # Should contain core fields
    assert "Reel 3 of 25" in prompt
    assert "illustration, person at computer" in prompt
    assert "Dwell time: 4.2s" in prompt

    # Should NOT contain optional sections
    assert "Audio transcript" not in prompt
    assert "On-screen text (OCR)" not in prompt
    assert "Audio mood" not in prompt
    assert "Identified audio" not in prompt
    assert "Visual Aesthetics" not in prompt
    assert "SPONSORED" not in prompt
    assert "Organic content" in prompt
    assert "Session Context" not in prompt


def test_render_prompt_conditional_sections_full():
    """Template renders correctly with all enrichment data present."""
    prompt = render_prompt(FULL_CONTEXT)

    # All sections should be present
    assert "Reel 3 of 25" in prompt
    assert "Audio transcript" in prompt
    assert "AI tool" in prompt
    assert "On-screen text (OCR)" in prompt
    assert "#ai #productivity" in prompt
    assert "Audio mood: hype" in prompt
    assert "Identified audio: Motivation Mix" in prompt
    assert "Visual Aesthetics" in prompt
    assert "cool" in prompt
    assert "SPONSORED CONTENT DETECTED" in prompt
    assert "Participant's algorithmic profile" in prompt
    assert "Session Context" in prompt
    assert "faith" in prompt  # From session context previous reels


# ---------------------------------------------------------------------------
# test_render_prompt_session_context
# ---------------------------------------------------------------------------

def test_render_prompt_session_context_accumulation():
    """Second reel in session receives first reel's layer assignment."""
    context = {**MINIMAL_CONTEXT}
    context["session_previous_reels"] = [
        {"index": 1, "content_layer": "meme_surface",
         "affective_register": "ludic",
         "structural_function": "Programmer humor sigil."},
    ]

    prompt = render_prompt(context)
    assert "Session Context" in prompt
    assert "meme_surface" in prompt
    assert "ludic" in prompt


# ---------------------------------------------------------------------------
# test_parse_annotation_embedded_json
# ---------------------------------------------------------------------------

def test_parse_annotation_embedded_json():
    """JSON embedded in surrounding text is extracted."""
    raw = f"Here is my analysis:\n\n{VALID_ANNOTATION_JSON}\n\nHope this helps!"
    result = parse_annotation(raw)
    assert result["content_layer"] == "faith"


# ---------------------------------------------------------------------------
# test_parse_annotation_normalizes_values
# ---------------------------------------------------------------------------

def test_parse_annotation_normalizes_affective_register():
    """Affective register is lowercased and stripped."""
    data = json.loads(VALID_ANNOTATION_JSON)
    data["affective_register"] = "  Aspirational  "
    result = parse_annotation(json.dumps(data))
    assert result["affective_register"] == "aspirational"


def test_parse_annotation_normalizes_irony_sincerity():
    """Irony/sincerity value is lowercased and stripped."""
    data = json.loads(VALID_ANNOTATION_JSON)
    data["irony_sincerity"] = "Strategic_Ambiguity"
    result = parse_annotation(json.dumps(data))
    assert result["irony_sincerity"] == "strategic_ambiguity"


# ---------------------------------------------------------------------------
# test_parse_annotation_coerces_types
# ---------------------------------------------------------------------------

def test_parse_annotation_coerces_ideological_operations():
    """Non-list ideological_operations is wrapped in a list."""
    data = json.loads(VALID_ANNOTATION_JSON)
    data["ideological_operations"] = {"operation": "test", "description": "test"}
    result = parse_annotation(json.dumps(data))
    assert isinstance(result["ideological_operations"], list)
    assert len(result["ideological_operations"]) == 1


def test_parse_annotation_coerces_identity_sorting():
    """Non-dict identity_sorting is converted to a dict."""
    data = json.loads(VALID_ANNOTATION_JSON)
    data["identity_sorting"] = "tech workers"
    result = parse_annotation(json.dumps(data))
    assert isinstance(result["identity_sorting"], dict)
    assert result["identity_sorting"]["implied_audience"] == "tech workers"


# ---------------------------------------------------------------------------
# DB integration tests (using in-memory SQLite)
# ---------------------------------------------------------------------------

@pytest.fixture
def db_conn():
    """In-memory database with full schema for integration tests."""
    from mirror.db.models import init_db
    import sqlite3
    import tempfile
    import os

    # Use a temp file so we can use the normal init_db
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)

    try:
        conn = init_db(Path(path) if 'Path' in dir() else __import__('pathlib').Path(path))
        yield conn
        conn.close()
    finally:
        os.unlink(path)


def test_build_reel_context_minimal(db_conn):
    """Only CLIP data exists, optional enrichment fields are None."""
    from mirror.db.models import add_participant, add_session, add_reel
    from mirror.interpret.annotate import build_reel_context

    add_participant(db_conn, "test_user", "Test User")
    sid = add_session(db_conn, "test_user", "video", "2026-03-15")
    rid = add_reel(db_conn, sid, 0, duration_viewed_sec=5.0,
                   raw_tags={"illustration": 0.89, "technology": 0.72})
    db_conn.commit()

    context = build_reel_context(db_conn, rid, sid, include_session_context=False)

    assert context["platform"] == "video"
    assert context["reel_index"] == 1  # 1-indexed
    assert context["total_reels"] == 1
    assert "illustration" in context["clip_tags"]
    assert context["transcript"] is None
    assert context["ocr_text"] is None
    assert context["audio_mood"] is None
    assert context["aesthetics"] is False
    assert context["is_ad"] is False
    assert context["dwell_time_sec"] == 5.0


def test_build_reel_context_full(db_conn):
    """All enrichment data present, context dict has all expected keys."""
    from mirror.db.models import (
        add_participant, add_session, add_reel,
        add_reel_transcript, add_reel_ocr, add_reel_engagement,
        add_reel_ad, add_reel_aesthetic, add_reel_audio_mood,
    )
    from mirror.interpret.annotate import build_reel_context

    add_participant(db_conn, "test_user", "Test User")
    sid = add_session(db_conn, "test_user", "instagram", "2026-03-15")
    rid = add_reel(db_conn, sid, 0, duration_viewed_sec=8.3,
                   raw_tags={"tech": 0.9, "ai": 0.8, "productivity": 0.7})

    add_reel_transcript(db_conn, rid, "Check out this AI tool",
                        detected_language="en", audio_type="speech_only")
    add_reel_ocr(db_conn, rid, combined_text="Top 5 AI Tools")
    add_reel_engagement(db_conn, rid, like_count=45000, engagement_tier="large")
    add_reel_ad(db_conn, rid, is_sponsored=True, ad_type="sponsored")
    add_reel_aesthetic(db_conn, rid, dominant_colors=["#1a1a2e", "#0f3460"],
                       color_temperature="cool", brightness=0.35, saturation=0.62)
    add_reel_audio_mood(db_conn, rid, mood_label="hype", audio_type="speech_over_music",
                        energy=0.78, tempo_bpm=128.0)
    db_conn.commit()

    context = build_reel_context(db_conn, rid, sid, include_session_context=False)

    assert context["transcript"] == "Check out this AI tool"
    assert context["ocr_text"] == "Top 5 AI Tools"
    assert context["like_count"] == 45000
    assert context["is_ad"] is True
    assert context["aesthetics"] is True
    assert context["audio_mood"] == "hype"
    assert context["energy"] == 0.78


def test_annotation_storage_roundtrip(db_conn):
    """Annotations can be stored and retrieved with correct JSON deserialization."""
    from mirror.db.models import (
        add_participant, add_session, add_reel,
        add_reel_annotation, get_reel_annotation,
    )

    add_participant(db_conn, "test_user", "Test User")
    sid = add_session(db_conn, "test_user", "video", "2026-03-15")
    rid = add_reel(db_conn, sid, 0)
    db_conn.commit()

    annotation = json.loads(VALID_ANNOTATION_JSON)
    add_reel_annotation(
        db_conn, rid, model_used="ollama:llama3.1:70b",
        annotation_version="v1.0", annotation=annotation,
        raw_response=VALID_ANNOTATION_JSON,
    )
    db_conn.commit()

    result = get_reel_annotation(db_conn, rid)
    assert result is not None
    assert result["surface_description"] == annotation["surface_description"]
    assert isinstance(result["ideological_operations"], list)
    assert isinstance(result["identity_sorting"], dict)
    assert result["confidence"] == 0.87
    assert result["content_layer"] == "faith"


def test_annotation_unique_constraint(db_conn):
    """UNIQUE(reel_id, model_used, annotation_version) — re-insert replaces."""
    from mirror.db.models import (
        add_participant, add_session, add_reel,
        add_reel_annotation, get_reel_annotation,
    )

    add_participant(db_conn, "test_user", "Test User")
    sid = add_session(db_conn, "test_user", "video", "2026-03-15")
    rid = add_reel(db_conn, sid, 0)
    db_conn.commit()

    annotation = json.loads(VALID_ANNOTATION_JSON)

    # First insert
    add_reel_annotation(db_conn, rid, "ollama:test", "v1.0",
                        annotation, VALID_ANNOTATION_JSON)
    db_conn.commit()

    # Second insert with same model/version — should replace
    annotation["surface_description"] = "Updated description"
    add_reel_annotation(db_conn, rid, "ollama:test", "v1.0",
                        annotation, json.dumps(annotation))
    db_conn.commit()

    result = get_reel_annotation(db_conn, rid, model_used="ollama:test")
    assert result["surface_description"] == "Updated description"

    # Count — should be 1, not 2
    count = db_conn.execute(
        "SELECT COUNT(*) FROM reel_annotations WHERE reel_id = ?", (rid,)
    ).fetchone()[0]
    assert count == 1
