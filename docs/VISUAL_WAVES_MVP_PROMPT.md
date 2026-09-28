# Build: Visual Waves MVP (desktop path)

Paste this into a Claude Code session with the `counter-ontology-mirror` repo loaded. Read `CLAUDE.md` first and follow its conventions strictly (one code path with two entry points, separate enrichment tables, no ALTER TABLE, lazy-loaded models, Rich output, error isolation per reel, `pathlib` everywhere; Cris works on Windows).

## What Mirror is now

Mirror is the visual layer of the Zeitgeist map. Zeitgeist reads text (Reddit, 4chan, Telegram). Mirror reads what forms visually first on Reels: aesthetics, templates, audio, motifs that circulate before the vocabulary reaches text platforms. The unit of analysis is the **wave**: a cluster of visually and textually similar reels that persists across sessions and has momentum at some timescale, including waves that are fading or dead.

This build closes the desktop loop: **MirrorGlass export → `mirror ingest browser` → `mirror waves compute` → a "Waves" page in the dashboard showing sessions as stratigraphic columns colored by wave.**

## Decisions already made (Cris)

- Input is Cris's own recorded scroll sessions. No automation, no fake accounts, no scraping behind logins.
- Label every output honestly: one algorithm's slice for one person, not a sample of culture.
- Linger time is signal. What the thumb pauses on is a relevance filter, and the visualization must show it.
- Keep frames (screenshots), embeddings, and text. The DOM path has no raw video, which satisfies "discard raw video of other people's faces."
- Analyze at the level of motifs and discourses, never individual people. Nothing is published by default.
- **Firewall:** Mirror never reads from or writes to Zeitgeist/figuralism data, scoreboards, or files.
- Show the whole field. Do not hide small clusters or noise by default.
- No LLM calls in this build. Interpretation is the human reader's job for now.

## Defaults chosen in the spec (not yet approved by Cris; implement them, and if you disagree, write the alternative to `docs/DECISIONS.md` instead of silently changing them)

- Account usernames are stored only as a salted hash, never in plaintext (supports "same creator recurs" counts without identifying people).
- Fused embedding = normalize(CLIP image + 0.5 × CLIP text of caption) when a caption exists, image only otherwise.
- HDBSCAN runs on a 10-dim UMAP projection; a separate 2-D UMAP is used only for plotting.
- In the stratigraphic column, band height is proportional to dwell time (with a toggle for uniform height).

---

## Part 0: Fix the MirrorGlass ZIP export (JavaScript)

**Bug (confirmed by reading the code):** `popup/popup.js:packageDomSession()` does `(await import(chrome.runtime.getURL('lib/jszip.min.js'))).default`. The bundled `jszip.min.js` (v3.10.1) is a UMD build, not an ES module: it has no default export and instead sets `window.JSZip`. So `.default` is `undefined`, `new JSZip()` throws, and the `catch` in `downloadSession()` silently falls back to downloading a JSON file **with the screenshots deleted**. Every DOM export so far has probably been screenshot-less, which kills the visual layer.

Also: `lib/export.js:buildManifest()` is never loaded anywhere, so the ZIP manifest (when it works) is the raw observer data, not the documented manifest shape.

Fix:
1. In `popup/popup.html`, load `../lib/jszip.min.js` and `../lib/export.js` with plain `<script>` tags **before** `popup.js`.
2. In `packageDomSession()`, use the global (`self.JSZip`). If it is missing, throw an error with a clear message.
3. Write `manifest.json` from `buildManifest(data)` so each reel carries `screenshot_file`. Make sure the screenshot filenames written into the ZIP (`reel_{index:03d}.jpg`) match `screenshot_file` exactly.
4. Make the fallback loud, not silent: if ZIP packaging fails, show the error in the popup and name the file `mirror_<id>_NO_SCREENSHOTS.json`.
5. Update `mirror-glass/README.md`: remove "(when mirror ingest browser is built)", and document that the ZIP can be ingested directly without unzipping.

The extension can't be exercised in the cloud sandbox. Keep the JS change minimal. At the end of your summary, list the exact manual check for Cris: load unpacked in Brave → capture ~10 reels → download → confirm the ZIP contains `manifest.json` and `screenshots/reel_001.jpg`, etc.

---

## Part 1: `mirror ingest browser`

New module `mirror/ingest/browser.py`. Core function:

```python
def ingest_browser_session(path: Path, participant_id: str,
                           generate_embeddings: bool = True,
                           force: bool = False) -> dict
```

Called by both `mirror ingest browser` (CLI) and `mirror/tools/inbox_watcher.py` (auto-ingest). One code path.

### Accepted inputs
- `.zip`: the ZIP wraps a folder (`mirror_<id>/manifest.json`, `mirror_<id>/screenshots/`). Find `manifest.json` at the root or one folder deep. Extract to a temp dir and delete it afterward. Mirror does not retain the ZIP.
- A directory (already unzipped).
- A `.json` (the no-screenshot fallback). Ingest the metadata, then print a yellow warning that this session can't join visual waves and should be re-exported after the Part 0 fix.

### Manifest parsing (be tolerant)
Accept both shapes:
- **Raw observer shape:** top-level `reels` (each reel is DOM data merged with engagement: `account` object `{username, display_name, verified}`, `caption`, `hashtags`, `like_count`, `comment_count`, `audio_label`, `is_sponsored`, `is_reel`, `video_duration_sec`, `dwell_time_ms`, `scroll_velocity_px_per_sec`, `pause_count`, `pause_duration_ms`, `liked`, `saved`, `shared`, `commented`, `tapped_profile`, `interaction_events`, `captured_at`), plus `session_start`, `session_end`, `capture_mode`.
- **`buildManifest` shape:** same fields plus `screenshot_file`, `mirror_glass_version`, `browser`, `session_duration_ms`.

Screenshot lookup: use `screenshot_file` if present, else `screenshots/reel_{reel_index:03d}.jpg`. A missing screenshot means that reel gets no image embedding; everything else still ingests.

### Dedup
Store `session_start` in `sessions.metadata`. If the same participant already has a `source='browser'` session with the same `session_start`, skip with a message unless `--force`. `--force` deletes the old session (cascades) and re-ingests.

### Mapping to existing tables (so profile, enrichment status, and annotation keep working)
- `sessions`: `source='browser'`, `source_file`=input path, `session_date`=date of `session_start`, `duration_sec` from `session_duration_ms` or `session_end - session_start`, `metadata`=`{capture_mode, mirror_glass_version, browser, session_start, like_count_source: "dom"}`.
- `reels` via `add_reel()`:
  - `reel_index`
  - `timestamp`=`captured_at`
  - `duration_viewed_sec`=`dwell_time_ms/1000`
  - `skipped`/`engagement_level`: **reuse `mirror.ingest.video.estimate_engagement`** (pass `{"duration_sec": dwell}` with the session average dwell).
  - `rewatched`: True only if `interaction_events` clearly indicates a rewatch, else False.
  - `thumbnail_path`: screenshot copied to `data/frames/<session_name>/reel_###.jpg` (same convention as `video.py`), with `session_name = browser_<session_start sanitized for filenames>`.
  - `embedding`: CLIP image embedding via `mirror.utils.vision`.
  - `raw_tags`: the same CLIP classification `video.py` uses (load the image with `cv2.imread` so it is BGR as `classify_scene` expects).
- `reel_engagement` via `add_reel_engagement()`: `like_count`, `engagement_tier` from **`mirror.enrich.engagement_ocr.classify_engagement_tier`**, `platform='instagram'`, `ocr_confidence=NULL` (the value came from the DOM, not OCR).
- `reel_ads` via `add_reel_ad()`: `is_sponsored`; `ad_type='paid_partnership'` if the caption contains "Paid partnership", else `'sponsored'` or `'organic'`.

### New table `reel_dom` (DOM-only fields; no ALTER TABLE)
`id, reel_id (FK, cascade), account_hash, account_verified, caption, hashtags (JSON), audio_label, comment_count, is_reel, video_duration_sec, scroll_velocity_px_per_sec, pause_count, pause_duration_ms, liked, saved, shared, commented, tapped_profile, interaction_events (JSON), caption_clip_embedding (JSON, 512-dim), created_at`.

Add `add_reel_dom / get_reel_dom / get_session_dom / get_participant_dom` in `models.py`. Add the table to `wipe_all()`, `get_audit_summary()`, and `migrate.py`'s `expected_tables`.

**`account_hash`** = sha256(local salt + username). The salt is generated on first use and stored in `data/keys/account_salt` (already gitignored). Never store the plaintext handle anywhere, including logs.

### Caption text embedding (image and text in one space)
Add `embed_text(text: str) -> np.ndarray` to `mirror/utils/vision.py`, using the already-loaded CLIP tokenizer and text encoder (ViT-B-32, same 512-dim space as the image embeddings). Truncate to CLIP's 77-token context. Normalize. Input text = caption + audio_label, joined; skip if empty. Keep the lazy-singleton pattern.

### CLI
```
mirror ingest browser PATH -p PARTICIPANT [--no-embeddings] [--force]
```
Show a Rich summary: reels ingested, reels with screenshots, reels with captions, sponsored count, mean dwell. Print the reminder `mirror waves compute -p <participant>` (consistent with "enrichment does not auto-trigger profile regeneration").

### Inbox watcher
Extend `mirror/tools/inbox_watcher.py` so `.zip` and `.json` files route to `ingest_browser_session()`. Video files keep their current path. Skip `--annotate` for browser sessions in this build and print a one-line note (annotation context doesn't read captions yet; that's a later change).

---

## Part 2: `mirror waves`

New module `mirror/analyze/waves.py`. Core function:

```python
def compute_visual_waves(participant_id: str, min_cluster_size: int = 5,
                         text_weight: float = 0.5) -> dict
```

1. Collect every reel for the participant that has an image embedding, across **all sessions and sources** (browser and video). Waves are cross-session by definition.
2. Fused vector per reel = L2-normalize(image + `text_weight` × caption_clip_embedding) if a caption embedding exists, else the image embedding.
3. Add a new function to `mirror/utils/clustering.py` (don't change `cluster_and_reduce`, which has other callers): UMAP to 10 dims (cosine) → sklearn HDBSCAN; plus a separate 2-D UMAP for plotting. Handle small N gracefully. Under ~30 reels, warn but still run.
4. Each cluster is a wave. Noise (`-1`) is kept as the "unclustered" row, never dropped.

### New tables
- `wave_runs`: `id, participant_id, created_at, params (JSON), n_reels, n_waves, noise_count`
- `reel_waves`: `run_id, reel_id, wave_id, x, y`
- `waves`: `run_id, wave_id, auto_label, human_label (nullable), reel_count, session_count, first_seen, last_seen, per_session_counts (JSON: session_id → count, chronological), dwell_share, reel_share, representative_reel_ids (JSON, up to 12 reels closest to the centroid), centroid (JSON)`

Add CRUD in `models.py`, and include these tables in `wipe_all()`, the audit summary, and `expected_tables`. Runs are append-only. The dashboard reads the latest run.

### Auto label (provisional; the human renames)
Top 2 CLIP zero-shot matches of the wave centroid against the existing content prompts in `vision.py`, plus the top 3 caption terms by frequency contrast (term frequency in the wave vs. across all reels; drop stopwords and hashtags' `#`). Format: `"dance, fitness · mewing / jawline / glowup"`.

### Linger and momentum (store these; they are the signal)
- `dwell_share` vs `reel_share`: a wave holding 20% of total dwell but 8% of reels is one the thumb pauses on.
- `per_session_counts` gives momentum at any timescale, including waves that faded or died. Don't compute trend scores yet; store the series.

### Known limitation (document it, don't solve it)
Wave IDs aren't stable across runs. Post-MVP: match each new wave to the previous run's waves by centroid similarity.

### CLI
```
mirror waves compute -p PARTICIPANT [--min-cluster-size 5] [--text-weight 0.5]
mirror waves list -p PARTICIPANT          # Rich table sorted by reel_count, includes the unclustered row
mirror waves rename RUN_ID WAVE_ID "name" # sets human_label
```

---

## Part 3: Dashboard "Waves" page

In `mirror/dashboard/app.py`: add `"Waves"` to the sidebar radio list, enable the participant selector for it, and route to a new `render_waves(participant_id)`.

1. **Header line, always visible:** "One algorithm's slice for one person. Not a sample of culture."
2. **Stratigraphic columns (the core view):** Plotly figure. X = sessions in chronological order (labeled with date and time). Y = scroll position, reel 1 at top. Each reel is a rectangle whose height is proportional to dwell (toggle for uniform height), colored by wave. Colors stay consistent across columns: the top 12 waves by reel_count get distinct categorical colors, the rest share a muted tone, unclustered is gray. Hover shows reel index, wave label, dwell seconds, and the first 80 chars of the caption. A first-time viewer should see at a glance that the feed has recurring bands of structure.
3. **Wave table:** label (human label if set, else auto), reels, sessions, first seen, last seen, dwell share next to reel share. Selecting a wave shows a thumbnail grid of its representative reels (`st.image` from `thumbnail_path`) and its per-session count series as a small bar chart.
4. **Map (secondary, collapsed by default):** 2-D UMAP scatter colored by wave.
5. **Empty state:** if there's no wave run, show the three commands to get there.

Keep the existing dark styling. No network calls.

---

## Part 4: Tests

Tests must not load CLIP or UMAP models. Mock `vision.embed_image`, `vision.embed_text`, and the classification call; use small synthetic embeddings for clustering. Keep the whole suite fast (currently 130 tests in ~3s).

- Fixture builder that writes temp MirrorGlass exports in all three forms: ZIP with nested folder (raw observer shape), ZIP with `buildManifest` shape, and screenshot-less `.json`.
- `test_ingest_zip_nested_folder`, `test_ingest_directory`, `test_ingest_json_fallback_warns`
- `test_manifest_both_shapes_parse`
- `test_missing_screenshot_reel_still_ingests`
- `test_dedup_skips_and_force_reingests`
- `test_account_hash_never_plaintext`: the username must not appear anywhere in the DB file bytes.
- `test_dwell_maps_to_engagement_level`
- `test_sponsored_and_paid_partnership_mapping`
- `test_like_count_goes_to_reel_engagement_with_tier`
- `test_fused_embedding_image_only_when_no_caption`
- `test_waves_keep_noise_row`
- `test_waves_dwell_share_vs_reel_share`
- `test_waves_per_session_counts_chronological`
- `test_wipe_all_clears_new_tables`
- `test_inbox_watcher_routes_zip_to_browser_ingest`

---

## Guardrails

- No reads or writes to any Zeitgeist/figuralism path or database.
- No network calls and no LLM calls in this build.
- No ALTER TABLE. New tables only, created with CREATE TABLE IF NOT EXISTS.
- New dependencies: none expected (open_clip, umap-learn, and scikit-learn are already core).
- Update `CLAUDE.md` (build status, key paths, common workflows) and the MirrorGlass README.
- Commit in logical commits (Part 0, Part 1, Part 2, Part 3, tests) on a branch named `visual-waves-mvp`, push the branch, and don't merge. Run the full test suite before each commit.

## Definition of done

Cris loads the fixed extension in Brave, scrolls Instagram, downloads the ZIP, then runs:

```
mirror ingest browser mirror_<id>.zip -p me
mirror waves compute -p me
mirror dashboard
```

The Waves page shows each session as a column of colored bands, with linger visible in band height, and a wave table he can click into to see the reels behind each wave.

## Out of scope

`synthesize.py`; feeding captions into `annotate.py`; linking visual waves to Zeitgeist text waves; stable wave IDs across runs; the iOS apps; the contrastive learning model; tab-capture `.webm` conversion.
