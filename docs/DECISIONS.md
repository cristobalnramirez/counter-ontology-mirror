# Decisions: visual waves MVP

Decisions made while building the `visual-waves-mvp` branch, and where the build departs
from the spec's defaults. Each says who made the call. Revisit any of them by editing this
file and the code together.

## Starting point

- **Built on the March 24, 2026 snapshot.** `main` on GitHub is a single commit
  (`d6bfb39`, 130 tests). Work done later on the old laptop (session-level `synthesize.py`,
  the FastAPI layer, the annotation v1.1 depth pass, the MirrorGlass dedup and screenshot
  fixes) is not in the remote. This branch does not touch `main`, so it can be reconciled
  with that work if the laptop comes back. (Claude, from the repo state.)

## Spec defaults, implemented as written

- Account handles are stored only as a salted sha256 (`reel_dom.account_hash`). The salt is
  generated on first use in `data/keys/account_salt` (gitignored). Handles are lowercased and
  stripped of `@` before hashing, since Instagram handles are case-insensitive.
- Fused embedding = normalize(image + 0.5 × text). Text is the caption embedding, else the
  mean of the OCR and transcript embeddings, else none.
- HDBSCAN runs on a 10-dim UMAP projection; a separate 2-D UMAP is used only for the map.

## Departures from the spec

**Band height defaults to √dwell, not linear dwell.** (Claude proposed it in the Build
Director thread before the build; not yet confirmed by Cris.) Dwell ran 0 to ~85s against a ~3s mean in Dispatch #1, so with linear
height one reel swallows a column. √dwell keeps linger visible (an 80s reel is ~9× a 1s
reel, not 80×) and a minimum band height keeps skipped reels visible. Linear dwell and
uniform height are both one click away on the page.

**Eight distinct wave colors, not twelve.** (Claude.) Past eight hues, categorical color
stops being distinguishable, and in a stratigraphic column any two waves can sit side by
side. The top 8 waves by reel count get a palette validated on the dashboard's `#0a0a0a`
surface (adjacent colorblind separation ≥ 8.4, normal-vision ≥ 19.3, contrast ≥ 3:1). Waves
9 and beyond share a muted tone; identity comes from hover, the legend, the wave table, and
the "inspect a wave" selector, which dims every other wave.

**Strays are demoted to noise after clustering.** (Claude, from a test result.) On synthetic
data with ~9% random reels, UMAP pulled every stray into the nearest cluster before HDBSCAN
saw it: the unclustered row came back empty and real waves were inflated. In the fused space
those strays sat far from their wave's centroid (cosine ≤ 0.19 against ≥ 0.70 for real
members). A member is now demoted when its similarity to the centroid falls below
median − 5·MAD for its wave (MAD floored at 0.02); a wave left below `min_cluster_size`
dissolves. On that data it caught 11/11 strays and demoted 0 real members. The rule is
relative, so it adapts to CLIP's high baseline similarity. It has not been tested on real
feeds yet. `wave_runs.params` records `outlier_mad_k` and how many reels were demoted.

**Handles are scrubbed from text, not just from the account field.** (Claude, applying the
spec's "never store the plaintext handle anywhere" and Cris's "motifs and discourses, never
individual people.") Captions, hashtags, OCR text, and transcripts have every `@mention`
replaced with `@[account]`, and the reel's own handle replaced wherever it appears. Audio
labels like `someone · Original audio` become `Original audio`, because on Reels the
original-audio label names the poster. Limitation: handles that phone OCR reads without an
`@` are not scrubbed, and the default OCR mask covers the top left while Reels puts the
handle at the bottom left. See `ios/PHONE_TO_WINDOWS.md`.

**Account hashing applies going forward only.** (Claude; flagged to Cris before the build.)
Any database from the old laptop already holds plaintext handles in annotation output
(`reel_annotations.raw_response` and readings that quote usernames). Nothing here scrubs
those retroactively. Run `mirror wipe` or re-annotate if that data comes back.

**Recycled DOM containers are merged at ingest.** (Claude.) This snapshot's MirrorGlass
records Instagram's second container for the same reel as a consecutive duplicate (same
account, same caption, near-zero dwell), which would double-count reels in waves and
distort linger. `mirror ingest browser` merges consecutive reels with the same account and
the same non-empty caption. Dwell takes the max (the containers overlap in time), and
interaction flags are OR'd. The summary reports how many were merged.

## Phone path

- **What blocks deleting a recording.** (Claude, interpreting "if enrichment partially
  failed, keep the video.") Any enrichment error blocks deletion, and so does a skipped OCR
  or transcription step: those produce the text waves use and cannot run again once the
  video is gone. A skipped `audio_id` (usually a missing `fpcalc` on Windows) does not
  block, or recordings would never be deleted. A failed text-clip step also blocks.
- **The session WAV goes with the video.** Enrichment extracts `data/audio/<recording>.wav`
  from the recording; it is deleted together with the video.
- **Duplicate recordings are removed.** A file whose sha256 matches an already-ingested
  session for the same participant is deleted from the inbox (archived with `--keep-video`).
- **Ingested MirrorGlass exports are removed from the inbox.** The export's manifest still
  holds plaintext handles, and Mirror keeps what it needs. `mirror ingest browser` run by
  hand never deletes the file you pass it.
- **Windows inbox.** If iCloud Drive exists but `Mirror/inbox` does not, the watcher
  creates it instead of erroring. It errors, listing both candidate locations, only when
  iCloud Drive itself is not found.
- **Shortcut file names use dashes** (`mirror_session_2026-09-27T20-15-03.mp4`). Windows
  cannot store colons in file names, so an ISO 8601 name with `20:15:03` would fail to sync
  through iCloud for Windows. The parser accepts both forms.
- **iOS cannot start a screen recording from Shortcuts or an automation.** The old docs said
  it could; they now say recording starts from Control Center and the automation only
  reminds (Screen Recording is not a Shortcuts action as of iOS 26).

## Session times

Browser `session_start` arrives in UTC. It is converted to local wall time for
`sessions.session_date`, because video sessions use the recording's local time; that way the
two sources sort and label together. The original UTC value stays in `sessions.metadata`
and is what browser dedup matches on.

## Known limitations (documented, not solved)

- Wave IDs are not stable across runs, so `mirror waves rename` labels apply to one run.
  Post-MVP: match each new wave to the previous run's waves by centroid similarity and
  carry the human label over.
- Rewatches are not detectable from a single-pass phone recording.
- Phone like counts come from OCR and are noisier than the browser's DOM counts.
- Scene detection can split one reel or merge two; threshold tuning is a separate task.

## Fixed along the way

- `mirror/db/migrate.py` indexed `reel_audio(audio_cluster_id)`, a column that does not
  exist, so `run_migrations()` always reported failure. It now indexes `cluster_id`.
- The CLI forces UTF-8 output on Windows so Rich does not crash on cp1252 consoles.
