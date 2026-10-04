"""
Browser ingestion: MirrorGlass DOM exports -> Mirror database.

Accepts the three things MirrorGlass can produce:
    mirror_<id>.zip                      manifest.json + screenshots/, possibly nested one folder deep
    mirror_<id>/                         the same, already unzipped
    mirror_<id>_NO_SCREENSHOTS.json      metadata only (the loud fallback); cannot join visual waves

Core function `ingest_browser_session()` is called by both `mirror ingest browser`
and the inbox watcher. One code path, two entry points.

Privacy: the account handle is stored only as a salted sha256 (reel_dom.account_hash).
The salt lives in data/keys/account_salt and is generated on first use. Handles that
appear inside captions or audio labels are scrubbed before anything is written.
"""

import hashlib
import json
import re
import secrets
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table

from mirror.utils.privacy import scrub_handles, scrub_audio_label  # noqa: F401 (re-exported)
from mirror.db.models import (
    get_connection, add_participant, add_session, add_reel, update_session_reel_count,
    add_reel_dom, add_reel_engagement, add_reel_ad, add_reel_text_clip,
    find_session_by_metadata, delete_session,
)

console = Console()

PROJECT_ROOT = Path(__file__).parent.parent.parent
REWATCH_EVENT_TYPES = {"rewatch", "rewatched", "replay", "loop"}
ORIGINAL_AUDIO = "Original audio"


# ---------------------------------------------------------------------------
# Account hashing
# ---------------------------------------------------------------------------

def get_account_salt(data_dir: Path) -> str:
    """Return the local salt for account hashing, generating it on first use."""
    salt_path = Path(data_dir) / "keys" / "account_salt"
    if salt_path.exists():
        salt = salt_path.read_text().strip()
        if salt:
            return salt
    salt_path.parent.mkdir(parents=True, exist_ok=True)
    salt = secrets.token_hex(32)
    salt_path.write_text(salt)
    return salt


def hash_account(username: str | None, salt: str) -> str | None:
    """Salted sha256 of a normalized handle. Instagram handles are case-insensitive."""
    if not username:
        return None
    normalized = username.strip().lstrip("@").lower()
    if not normalized:
        return None
    return hashlib.sha256((salt + normalized).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------

def _find_manifest(root: Path) -> Path | None:
    """manifest.json at the root or one folder deep."""
    direct = root / "manifest.json"
    if direct.is_file():
        return direct
    for child in sorted(p for p in root.iterdir() if p.is_dir()):
        candidate = child / "manifest.json"
        if candidate.is_file():
            return candidate
    return None


def _safe_extract(zf: zipfile.ZipFile, dest: Path):
    """Extract a ZIP, refusing members that would land outside dest."""
    dest = dest.resolve()
    for member in zf.infolist():
        target = (dest / member.filename).resolve()
        if dest != target and dest not in target.parents:
            raise ValueError(f"Unsafe path in ZIP: {member.filename}")
    zf.extractall(dest)


@contextmanager
def open_export(path: Path):
    """Yield (manifest_dict, base_dir_or_None, kind) for a ZIP, directory, or JSON.

    ZIPs are extracted to a temp dir that is deleted on exit; Mirror does not
    retain the ZIP or its extracted copy.
    """
    path = Path(path)
    if path.is_dir():
        manifest_path = _find_manifest(path)
        if manifest_path is None:
            raise FileNotFoundError(f"No manifest.json found in {path} (or one folder deep)")
        yield json.loads(manifest_path.read_text(encoding="utf-8")), manifest_path.parent, "directory"
    elif path.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory(prefix="mirror_browser_") as tmp:
            tmp_path = Path(tmp)
            with zipfile.ZipFile(path) as zf:
                _safe_extract(zf, tmp_path)
            manifest_path = _find_manifest(tmp_path)
            if manifest_path is None:
                raise FileNotFoundError(f"No manifest.json found inside {path.name}")
            yield json.loads(manifest_path.read_text(encoding="utf-8")), manifest_path.parent, "zip"
    elif path.suffix.lower() == ".json":
        yield json.loads(path.read_text(encoding="utf-8")), None, "json"
    else:
        raise ValueError(f"Unsupported input: {path} (expected .zip, .json, or a directory)")


# ---------------------------------------------------------------------------
# Manifest parsing
# ---------------------------------------------------------------------------

def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _to_local_naive(dt: datetime) -> datetime:
    """Convert an aware datetime to local wall time without tzinfo, so browser
    sessions sort and display alongside video sessions (which use local mtime)."""
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt


def _parse_like_count(value) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    from mirror.enrich.engagement_ocr import parse_engagement_count
    return parse_engagement_count(str(value))


def _account_fields(reel: dict) -> tuple[str | None, bool | None]:
    """Return (username, verified) from either an account object or a bare string."""
    account = reel.get("account")
    if isinstance(account, dict):
        return account.get("username"), account.get("verified")
    if isinstance(account, str):
        return account, None
    return reel.get("username"), reel.get("verified")


def parse_manifest(manifest: dict) -> dict:
    """Normalize both manifest shapes (raw observer data and buildManifest output).

    Returns {"session": {...}, "reels": [ {...}, ... ]} with reels in scroll order.
    Raises ValueError for JSON that is not a MirrorGlass export.
    """
    if not isinstance(manifest, dict) or not isinstance(manifest.get("reels"), list) \
            or not manifest.get("session_start"):
        raise ValueError("Not a MirrorGlass export (needs a 'reels' list and 'session_start')")
    reels_raw = manifest["reels"]
    reels = []
    for position, reel in enumerate(reels_raw, start=1):
        if not isinstance(reel, dict):
            continue
        username, verified = _account_fields(reel)
        index = reel.get("reel_index")
        try:
            index = int(index)
        except (TypeError, ValueError):
            index = position
        dwell_ms = reel.get("dwell_time_ms")
        reels.append({
            "reel_index": index,
            "captured_at": reel.get("captured_at"),
            "screenshot_file": reel.get("screenshot_file", "__absent__"),
            "username": username,
            "verified": verified,
            "caption": reel.get("caption"),
            "hashtags": reel.get("hashtags") or [],
            "like_count": _parse_like_count(reel.get("like_count")),
            "comment_count": _parse_like_count(reel.get("comment_count")),
            "audio_label": reel.get("audio_label"),
            "is_sponsored": bool(reel.get("is_sponsored")),
            "is_reel": reel.get("is_reel"),
            "video_duration_sec": reel.get("video_duration_sec"),
            "dwell_sec": (float(dwell_ms) / 1000.0) if dwell_ms is not None else None,
            "scroll_velocity_px_per_sec": reel.get("scroll_velocity_px_per_sec"),
            "pause_count": reel.get("pause_count"),
            "pause_duration_ms": reel.get("pause_duration_ms"),
            "liked": bool(reel.get("liked")),
            "saved": bool(reel.get("saved")),
            "shared": bool(reel.get("shared")),
            "commented": bool(reel.get("commented")),
            "tapped_profile": bool(reel.get("tapped_profile")),
            "interaction_events": reel.get("interaction_events") or [],
        })

    start = _parse_iso(manifest.get("session_start"))
    end = _parse_iso(manifest.get("session_end"))
    duration_ms = manifest.get("session_duration_ms")
    if duration_ms is not None:
        duration_sec = float(duration_ms) / 1000.0
    elif start and end:
        duration_sec = (end - start).total_seconds()
    else:
        duration_sec = None

    return {
        "session": {
            "session_start": manifest.get("session_start"),
            "start_dt": start,
            "duration_sec": duration_sec,
            "capture_mode": manifest.get("capture_mode", "dom"),
            "mirror_glass_version": manifest.get("mirror_glass_version"),
            "browser": manifest.get("browser"),
            "platform": manifest.get("platform", "instagram"),
        },
        "reels": reels,
    }


def merge_recycled_duplicates(reels: list[dict]) -> tuple[list[dict], int]:
    """Collapse Instagram's DOM container recycling.

    Instagram renders a second container for the same reel slot, which the
    observer records as a consecutive duplicate (same account, same caption,
    near-zero dwell). Merge those into the first record. Dwell takes the max
    (the two containers overlap in time; summing would double-count), flags
    are OR'd, and a missing screenshot is filled from the duplicate.
    """
    kept: list[dict] = []
    merged = 0
    for reel in reels:
        prev = kept[-1] if kept else None
        if (
            prev is not None
            and reel.get("username") and prev.get("username")
            and reel["username"].lower() == prev["username"].lower()
            and (reel.get("caption") or "").strip()
            and (reel.get("caption") or "").strip() == (prev.get("caption") or "").strip()
        ):
            dwells = [d for d in (prev.get("dwell_sec"), reel.get("dwell_sec")) if d is not None]
            prev["dwell_sec"] = max(dwells) if dwells else None
            for flag in ("liked", "saved", "shared", "commented", "tapped_profile", "is_sponsored"):
                prev[flag] = bool(prev.get(flag)) or bool(reel.get(flag))
            prev["interaction_events"] = (prev.get("interaction_events") or []) + (
                reel.get("interaction_events") or [])
            prev.setdefault("_alt_indexes", []).append(reel["reel_index"])
            if prev.get("screenshot_file") in (None, "__absent__") and reel.get(
                    "screenshot_file") not in (None, "__absent__"):
                prev["screenshot_file"] = reel["screenshot_file"]
            merged += 1
            continue
        kept.append(reel)
    return kept, merged


def _screenshot_candidates(reel: dict, base_dir: Path | None) -> list[Path]:
    if base_dir is None:
        return []
    candidates = []
    ss = reel.get("screenshot_file")
    if ss not in (None, "__absent__"):
        candidates.append(base_dir / ss)
    for idx in [reel["reel_index"]] + reel.get("_alt_indexes", []):
        candidates.append(base_dir / "screenshots" / f"reel_{int(idx):03d}.jpg")
    return candidates


def _find_screenshot(reel: dict, base_dir: Path | None) -> Path | None:
    for candidate in _screenshot_candidates(reel, base_dir):
        if candidate.is_file():
            return candidate
    return None


def classify_ad(caption: str | None, is_sponsored: bool) -> tuple[bool, str]:
    """Map DOM ad signals to (is_sponsored, ad_type) using reel_ads' vocabulary."""
    if caption and "paid partnership" in caption.lower():
        return True, "paid_partnership"
    if is_sponsored:
        return True, "sponsored"
    return False, "organic"


def _is_rewatch(events: list) -> bool:
    for e in events or []:
        if isinstance(e, dict) and str(e.get("type", "")).lower() in REWATCH_EVENT_TYPES:
            return True
    return False


def _session_name(session_start: str | None) -> str:
    stamp = session_start or datetime.now().isoformat()
    return "browser_" + re.sub(r"[^0-9A-Za-z]+", "-", stamp).strip("-")


# ---------------------------------------------------------------------------
# Core function
# ---------------------------------------------------------------------------

def ingest_browser_session(path: Path, participant_id: str,
                           generate_embeddings: bool = True,
                           force: bool = False,
                           data_dir: Path = None,
                           db_path: Path = None) -> dict:
    """Ingest one MirrorGlass export (ZIP, directory, or metadata-only JSON).

    Returns a summary dict. If the same participant already has a browser
    session with the same session_start, returns {"skipped": True, ...}
    unless force=True, which deletes the old session and re-ingests.
    """
    from mirror.ingest.video import classify_scene, estimate_engagement

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Not found: {path}")
    data_dir = Path(data_dir) if data_dir else PROJECT_ROOT / "data"
    salt = get_account_salt(data_dir)

    with open_export(path) as (manifest, base_dir, kind):
        parsed = parse_manifest(manifest)
        session_meta = parsed["session"]
        reels, merged = merge_recycled_duplicates(parsed["reels"])

        if kind == "json":
            console.print(
                "[yellow]Metadata-only export: this session has no screenshots and "
                "cannot join visual waves. Re-export it from MirrorGlass as a ZIP and "
                "re-ingest with --force.[/yellow]"
            )

        start_dt = session_meta["start_dt"]
        session_date = (_to_local_naive(start_dt) if start_dt else datetime.now()).isoformat(
            timespec="seconds")
        session_name = _session_name(session_meta["session_start"])
        metadata = {
            "capture_mode": session_meta["capture_mode"],
            "mirror_glass_version": session_meta["mirror_glass_version"],
            "browser": session_meta["browser"],
            "session_start": session_meta["session_start"],
            "like_count_source": "dom",
            "platform": session_meta["platform"],
            "export_kind": kind,
            "merged_duplicates": merged,
        }

        known_dwells = [r["dwell_sec"] for r in reels if r["dwell_sec"] is not None]
        avg_dwell = float(np.mean(known_dwells)) if known_dwells else 0.0

        stats = {"screenshots": 0, "captions": 0, "sponsored": 0, "screenshot_failures": 0}

        with get_connection(db_path) as conn:
            add_participant(conn, participant_id)

            if session_meta["session_start"]:
                existing = find_session_by_metadata(
                    conn, participant_id, "browser", "session_start",
                    session_meta["session_start"])
                upgrade = False
                if existing:
                    try:
                        prev_kind = json.loads(existing.get("metadata") or "{}").get("export_kind")
                    except ValueError:
                        prev_kind = None
                    # A ZIP or folder replaces a metadata-only JSON ingest of the same session
                    upgrade = prev_kind == "json" and kind != "json"
                if existing and not (force or upgrade):
                    console.print(
                        f"[yellow]Already ingested as session {existing['id']} "
                        f"(same session_start). Use --force to re-ingest.[/yellow]"
                    )
                    return {"skipped": True, "session_id": existing["id"],
                            "session_name": session_name}
                if existing:
                    delete_session(conn, existing["id"])
                    why = "--force" if force else "screenshots now available"
                    console.print(f"[dim]{why}: replaced previous session {existing['id']}[/dim]")

            session_id = add_session(
                conn, participant_id, "browser", session_date,
                duration_sec=session_meta["duration_sec"],
                source_file=str(path),
                metadata=metadata,
            )

            frames_dir = data_dir / "frames" / session_name
            for reel in reels:
                idx = reel["reel_index"]
                dwell = reel["dwell_sec"]

                if dwell is not None:
                    eng = estimate_engagement({"duration_sec": dwell}, avg_dwell)
                    engagement_level, skipped = eng["engagement_level"], eng["skipped"]
                else:
                    engagement_level, skipped = None, False

                thumb_path, embedding, raw_tags = None, None, None
                shot = _find_screenshot(reel, base_dir)
                if shot is not None:
                    try:
                        import cv2
                        frame = cv2.imread(str(shot))  # BGR, as classify_scene expects
                        if frame is None:
                            raise ValueError("unreadable image")
                        frames_dir.mkdir(parents=True, exist_ok=True)
                        dest = frames_dir / f"reel_{idx:03d}.jpg"
                        shutil.copyfile(shot, dest)
                        thumb_path = str(dest)
                        classification = classify_scene(frame, generate_embedding=generate_embeddings)
                        raw_tags = classification["tags"]
                        embedding = classification["embedding"]
                        stats["screenshots"] += 1
                    except Exception as e:  # error isolation per reel
                        stats["screenshot_failures"] += 1
                        console.print(f"  [yellow]Reel {idx}: screenshot skipped ({e})[/yellow]")

                reel_id = add_reel(
                    conn, session_id,
                    reel_index=idx,
                    duration_viewed_sec=dwell,
                    skipped=skipped,
                    rewatched=_is_rewatch(reel["interaction_events"]),
                    engagement_level=engagement_level,
                    thumbnail_path=thumb_path,
                    embedding=embedding,
                    raw_tags=raw_tags,
                    timestamp=reel["captured_at"],
                )

                username = reel["username"]
                caption = scrub_handles(reel["caption"], username)
                audio_label = scrub_audio_label(reel["audio_label"], username)
                hashtags = [scrub_handles(h, username) for h in reel["hashtags"] if h]

                add_reel_dom(
                    conn, reel_id,
                    account_hash=hash_account(username, salt),
                    account_verified=reel["verified"],
                    caption=caption,
                    hashtags=hashtags,
                    audio_label=audio_label,
                    comment_count=reel["comment_count"],
                    is_reel=reel["is_reel"],
                    video_duration_sec=reel["video_duration_sec"],
                    scroll_velocity_px_per_sec=reel["scroll_velocity_px_per_sec"],
                    pause_count=reel["pause_count"],
                    pause_duration_ms=reel["pause_duration_ms"],
                    liked=reel["liked"],
                    saved=reel["saved"],
                    shared=reel["shared"],
                    commented=reel["commented"],
                    tapped_profile=reel["tapped_profile"],
                    interaction_events=reel["interaction_events"],
                )

                from mirror.enrich.engagement_ocr import classify_engagement_tier
                add_reel_engagement(
                    conn, reel_id,
                    like_count=reel["like_count"],
                    engagement_tier=classify_engagement_tier(reel["like_count"]),
                    platform=session_meta["platform"] or "instagram",
                    ocr_confidence=None,  # from the DOM, not OCR
                )

                is_sponsored, ad_type = classify_ad(reel["caption"], reel["is_sponsored"])
                add_reel_ad(conn, reel_id, is_sponsored=is_sponsored, ad_type=ad_type,
                            platform=session_meta["platform"] or "instagram")
                if is_sponsored:
                    stats["sponsored"] += 1

                # "Original audio" says nothing about content; identical text on many
                # reels would pull them together in the fused space.
                audio_text = None if audio_label == ORIGINAL_AUDIO else audio_label
                text = " ".join(t for t in (caption, audio_text) if t and t.strip()).strip()
                if text:
                    stats["captions"] += 1
                    text_embedding = None
                    if generate_embeddings:
                        try:
                            from mirror.utils import vision
                            text_embedding = vision.embed_text(text)
                        except Exception as e:
                            console.print(f"  [yellow]Reel {idx}: caption embedding failed ({e})[/yellow]")
                    add_reel_text_clip(conn, reel_id, "caption", text,
                                       embedding=text_embedding)

            update_session_reel_count(conn, session_id)

    # Discourse layer: captions, embedded over their full length (multilingual)
    discourse = 0
    if generate_embeddings and stats["captions"]:
        try:
            from mirror.enrich.discourse import embed_discourse_session
            discourse = sum(embed_discourse_session(session_id, db_path=db_path).values())
        except Exception as e:
            console.print(f"  [yellow]Discourse embedding failed ({e}). Rerun later: "
                          f"mirror enrich discourse --session {session_id}[/yellow]")

    result = {
        "skipped": False,
        "session_id": session_id,
        "session_name": session_name,
        "session_date": session_date,
        "reel_count": len(reels),
        "screenshots": stats["screenshots"],
        "screenshot_failures": stats["screenshot_failures"],
        "captions": stats["captions"],
        "discourse": discourse,
        "sponsored": stats["sponsored"],
        "mean_dwell_sec": round(avg_dwell, 2),
        "merged_duplicates": merged,
        "export_kind": kind,
    }
    _print_summary(result, participant_id)
    return result


def _print_summary(result: dict, participant_id: str):
    table = Table(title=f"Browser session {result['session_id']}", show_header=False)
    table.add_column("", style="dim")
    table.add_column("", justify="right")
    table.add_row("Reels ingested", str(result["reel_count"]))
    table.add_row("Reels with screenshots", str(result["screenshots"]))
    table.add_row("Reels with captions", str(result["captions"]))
    table.add_row("Sponsored", str(result["sponsored"]))
    table.add_row("Mean dwell", f"{result['mean_dwell_sec']:.1f}s")
    if result["merged_duplicates"]:
        table.add_row("Recycled duplicates merged", str(result["merged_duplicates"]))
    console.print(table)
    if result["reel_count"] and result["screenshots"] == 0:
        console.print("[yellow]No screenshots: these reels cannot join visual waves.[/yellow]")
    console.print(
        f"[dim]Next: [bold]mirror waves compute -p {participant_id}[/bold] "
        f"to cluster reels into visual and discourse waves.[/dim]"
    )
