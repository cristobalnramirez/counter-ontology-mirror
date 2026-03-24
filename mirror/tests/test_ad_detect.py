"""Tests for ad detection: string matching, CLIP tag mapping, classification."""

from mirror.enrich.ad_detect import (
    _check_sponsored,
    _check_cta,
    classify_ad_category,
    _load_ad_strings,
    _default_ad_strings,
    CLIP_TAG_TO_AD_CATEGORY,
)


# --- _load_ad_strings ---

def test_default_ad_strings_has_sponsored():
    strings = _default_ad_strings()
    assert "Sponsored" in strings["sponsored_labels"]
    assert "Paid partnership" in strings["sponsored_labels"]


def test_default_ad_strings_has_cta():
    strings = _default_ad_strings()
    assert "Shop Now" in strings["cta_strings"]
    assert "Learn More" in strings["cta_strings"]


def test_load_ad_strings_returns_both_keys():
    strings = _load_ad_strings()
    assert "sponsored_labels" in strings
    assert "cta_strings" in strings
    assert len(strings["sponsored_labels"]) > 0
    assert len(strings["cta_strings"]) > 0


# --- _check_sponsored ---

def test_sponsored_detected():
    ad_strings = _default_ad_strings()
    ocr = [("Sponsored", 0.85)]
    is_sp, ad_type, brand, conf = _check_sponsored(ocr, ad_strings)
    assert is_sp is True
    assert ad_type == "sponsored"
    assert brand is None
    assert conf >= 0.7


def test_sponsored_low_confidence():
    ad_strings = _default_ad_strings()
    ocr = [("Sponsored", 0.5)]
    is_sp, ad_type, brand, conf = _check_sponsored(ocr, ad_strings)
    assert is_sp is False
    assert ad_type == "organic"


def test_paid_partnership_with_brand():
    ad_strings = _default_ad_strings()
    ocr = [("Paid partnership with Nike", 0.9)]
    is_sp, ad_type, brand, conf = _check_sponsored(ocr, ad_strings)
    assert is_sp is True
    assert ad_type == "paid_partnership"
    assert brand == "Nike"


def test_paid_partnership_no_brand_match():
    ad_strings = _default_ad_strings()
    ocr = [("Paid partnership", 0.8)]
    is_sp, ad_type, brand, conf = _check_sponsored(ocr, ad_strings)
    assert is_sp is True
    assert ad_type == "paid_partnership"
    # brand should be the full text since regex doesn't find "with ..."
    assert brand == "Paid partnership"


def test_no_sponsored_detected():
    ad_strings = _default_ad_strings()
    ocr = [("Hello world", 0.9), ("Some text", 0.8)]
    is_sp, ad_type, brand, conf = _check_sponsored(ocr, ad_strings)
    assert is_sp is False
    assert ad_type == "organic"
    assert brand is None


def test_empty_ocr_results():
    ad_strings = _default_ad_strings()
    is_sp, ad_type, brand, conf = _check_sponsored([], ad_strings)
    assert is_sp is False
    assert ad_type == "organic"


def test_multilingual_sponsored():
    ad_strings = _default_ad_strings()
    ocr = [("Publicidad", 0.85)]
    is_sp, ad_type, brand, conf = _check_sponsored(ocr, ad_strings)
    assert is_sp is True
    assert ad_type == "sponsored"


def test_case_insensitive_match():
    ad_strings = _default_ad_strings()
    ocr = [("SPONSORED", 0.8)]
    is_sp, ad_type, brand, conf = _check_sponsored(ocr, ad_strings)
    assert is_sp is True


def test_substring_match():
    ad_strings = _default_ad_strings()
    # "Sponsored" embedded in longer text
    ocr = [("This is Sponsored content", 0.75)]
    is_sp, ad_type, brand, conf = _check_sponsored(ocr, ad_strings)
    assert is_sp is True


# --- _check_cta ---

def test_cta_detected():
    ad_strings = _default_ad_strings()
    ocr = [("Shop Now", 0.8)]
    cta = _check_cta(ocr, ad_strings)
    assert cta == "Shop Now"


def test_cta_learn_more():
    ad_strings = _default_ad_strings()
    ocr = [("Learn More", 0.7)]
    cta = _check_cta(ocr, ad_strings)
    assert cta == "Learn More"


def test_cta_not_detected():
    ad_strings = _default_ad_strings()
    ocr = [("Random text", 0.9)]
    cta = _check_cta(ocr, ad_strings)
    assert cta is None


def test_cta_empty():
    ad_strings = _default_ad_strings()
    cta = _check_cta([], ad_strings)
    assert cta is None


# --- classify_ad_category ---

def test_classify_fashion():
    reel = {"raw_tags": {"content_type": "fashion"}}
    assert classify_ad_category(reel) == "fashion"


def test_classify_fitness_maps_to_health():
    reel = {"raw_tags": {"content_type": "fitness"}}
    assert classify_ad_category(reel) == "health_wellness"


def test_classify_comedy_maps_to_entertainment():
    reel = {"raw_tags": {"content_type": "comedy"}}
    assert classify_ad_category(reel) == "entertainment"


def test_classify_unknown_maps_to_other():
    reel = {"raw_tags": {"content_type": "some_new_tag"}}
    assert classify_ad_category(reel) == "other"


def test_classify_empty_tags():
    reel = {"raw_tags": {}}
    assert classify_ad_category(reel) == "other"


def test_classify_no_tags():
    reel = {}
    assert classify_ad_category(reel) == "other"


def test_classify_string_tags():
    import json
    reel = {"raw_tags": json.dumps({"content_type": "tech_gadget"})}
    assert classify_ad_category(reel) == "tech"


# --- CLIP_TAG_TO_AD_CATEGORY coverage ---

def test_all_clip_tags_mapped():
    """Every tag in the mapping resolves to a non-empty category."""
    for tag, cat in CLIP_TAG_TO_AD_CATEGORY.items():
        assert isinstance(cat, str) and len(cat) > 0, f"Tag '{tag}' has empty category"


def test_expected_clip_tags_present():
    """Key CLIP tags from classify.py vocabulary are in the mapping."""
    expected = [
        "fashion", "beauty", "tech_gadget", "food", "finance",
        "gaming", "education", "health", "fitness", "travel",
    ]
    for tag in expected:
        assert tag in CLIP_TAG_TO_AD_CATEGORY, f"Expected tag '{tag}' not in mapping"
