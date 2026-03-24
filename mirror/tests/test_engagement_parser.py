"""Tests for engagement count parser and tier classification."""

from mirror.enrich.engagement_ocr import parse_engagement_count, classify_engagement_tier


# --- parse_engagement_count ---

# Abbreviations
def test_abbrev_k():
    assert parse_engagement_count("1.2K") == 1200

def test_abbrev_k_tens():
    assert parse_engagement_count("12.3K") == 12300

def test_abbrev_m():
    assert parse_engagement_count("3.4M") == 3400000

def test_abbrev_k_round():
    assert parse_engagement_count("100K") == 100000

def test_abbrev_b():
    assert parse_engagement_count("1.2B") == 1200000000

def test_abbrev_lowercase():
    assert parse_engagement_count("1.2k") == 1200

# Plain numbers
def test_plain_small():
    assert parse_engagement_count("892") == 892

def test_plain_comma():
    assert parse_engagement_count("1,234") == 1234

def test_plain_zero():
    assert parse_engagement_count("0") == 0

# Empty/None/garbage
def test_empty():
    assert parse_engagement_count("") is None

def test_none():
    assert parse_engagement_count(None) is None

def test_garbage():
    assert parse_engagement_count("abc") is None

def test_ambiguous_decimal():
    assert parse_engagement_count("12.3") is None

def test_whitespace():
    assert parse_engagement_count("   ") is None

# "and X others" format
def test_and_others_comma():
    assert parse_engagement_count("Liked by user and 5,432 others") == 5432

def test_and_others_abbrev():
    assert parse_engagement_count("Liked by user and 12K others") == 12000

def test_and_others_plain():
    assert parse_engagement_count("and 892 others") == 892


# --- classify_engagement_tier ---

def test_tier_micro():
    assert classify_engagement_tier(500) == "micro"

def test_tier_small():
    assert classify_engagement_tier(5000) == "small"

def test_tier_medium():
    assert classify_engagement_tier(50000) == "medium"

def test_tier_large():
    assert classify_engagement_tier(500000) == "large"

def test_tier_viral():
    assert classify_engagement_tier(5000000) == "viral"

def test_tier_none():
    assert classify_engagement_tier(None) == "unknown"

def test_tier_zero():
    assert classify_engagement_tier(0) == "micro"

def test_tier_boundary_1000():
    assert classify_engagement_tier(1000) == "small"
