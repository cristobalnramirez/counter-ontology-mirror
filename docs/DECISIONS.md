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
individual people.") Every `@mention` becomes `@[account]` before storage in browser
captions and hashtags, phone OCR text (`reel_ocr`), and transcripts (`reel_transcripts`);
the scrub lives in `mirror/utils/privacy.py`. On the browser path the reel's own handle is
also replaced wherever it appears as a whole handle (not inside other words, and not as a
hashtag: `#dance` stays). Audio labels like `someone · Original audio` become
`Original audio`, because on Reels the original-audio label names the poster; that
placeholder alone is not used as caption text, since identical text on many reels would pull
them together. Limitation: handles that phone OCR reads without an `@` are not scrubbed,
and the default OCR mask covers the top left while Reels puts the handle at the bottom left.
See `ios/PHONE_TO_WINDOWS.md`.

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
  failed, keep the video"; tightened after an independent review.) Deletion is judged on
  what the database holds, not on status strings: OCR and transcription catch errors per
  reel and still report "success" (a model that fails to download fails every reel), so
  each must have stored rows for at least 90% of the session's reels. Any enrichment error,
  a skipped OCR or transcription step, or a failed text-clip step also blocks. A skipped
  `audio_id` (usually a missing `fpcalc` on Windows) does not block, or recordings would
  never be deleted.
- **A recording is a duplicate only once its session completed.** After a run, the session
  records `pipeline: complete` or `incomplete` (with reasons) in its metadata. A file whose
  sha256 matches a *complete* session for the same participant is removed from the inbox
  (archived with `--keep-video`). A match on an *incomplete* session (watcher stopped
  mid-enrichment, or a failed run moved back from the archive) is reprocessed from scratch.
- **One watcher per data folder.** `mirror watch` takes an OS file lock on
  `data/watch.lock` and refuses to start if another watcher holds it; two watchers would
  each treat the other's in-progress session as unfinished and reprocess it. The OS
  releases the lock if the process dies, so a crash never leaves it stuck. A session with
  no reels in the database also blocks deletion.
- **The session WAV goes with the video, first.** Enrichment extracts
  `data/audio/<recording>.wav` from the recording. It is deleted before the video, so a
  locked video (Windows) never leaves the audio behind; the duplicate pass removes the
  video later. Reprocessing an unfinished session deletes its WAV (an interrupted ffmpeg
  run can leave it truncated) along with the old session's thumbnails and session JSON.
- **MirrorGlass exports.** An ingested export is removed from the inbox: its manifest still
  holds plaintext handles, and Mirror keeps what it needs. An export is kept (moved to the
  archive) when it was skipped as already ingested or when some screenshots failed to
  process, so it can be re-ingested with `--force`. A ZIP or folder automatically replaces
  an earlier metadata-only JSON ingest of the same session. JSON that is not a MirrorGlass
  export (no `reels` list or `session_start`) is rejected and left alone. `mirror ingest
  browser` run by hand never deletes the file you pass it.
- **One bad file does not stop the watcher.** Errors while processing a file (for example a
  Windows file lock) are printed and the watcher keeps running.
- **Windows inbox.** If iCloud Drive exists but `Mirror/inbox` does not, the watcher
  creates it instead of erroring. It errors, listing both candidate locations, only when
  iCloud Drive itself is not found.
- **Shortcut file names come from the recording's creation date**, not the time the
  shortcut runs, so phone sessions sort correctly against browser sessions.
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

## Discourse layer and comments (added Oct 3)

Asked for after the MVP: catch the ideology of a reel when it lives in what is said or sung,
and read the comments when they are opened.

- **A second layer, not a heavier text weight.** CLIP's text encoder reads 77 tokens and
  learned from image captions, so it truncates a monologue's thesis and cannot tell opposing
  arguments on one topic apart. Discourse waves use a multilingual sentence model
  (`paraphrase-multilingual-MiniLM-L12-v2`, 384-dim) over the full text, chunked at 60
  words and averaged. Multilingual so a Spanish and an English version of one argument land
  together. Stored in `reel_discourse`, one row per source.
- **What a reel says = spoken + on-screen + caption**, equal weight. Comments are stored as
  a fourth source but are not part of the reel's vector: they are the reply, not the message,
  and mixing them in would split identical reels by whether the comments were opened.
  The dashboard shows them beside each wave ("What came back").
- **Song identity stays out of the vector.** A title says little about a song's meaning,
  and lyrics are only present when Whisper transcribes them (it handles singing badly and
  invents stock lines over music; those are filtered). Named sounds (browser audio labels,
  opt-in Shazam IDs) are listed per wave instead.
- **Wordless reels are kept** as the "no words" row (wave id -2) with its own dwell share.
  Discourse shares are of every reel in the run, so that row reads as "how much of the
  scroll carried no message in words".
- **Runs share the wave tables.** `params.layer` is `visual` or `discourse`; runs stored
  before this have no key and read as visual. No schema change to `wave_runs`.
- **Word labels need lift.** A word must be 1.5x as common in a wave as overall to name it
  (both layers), so words every reel shares stop appearing in every label.
- **Comment sheet detection is two-stage.** Ingest runs a pixel test four times a second
  (flat dark or light band low on the screen, not flat at the top) and records candidate
  spans in `reel_comments`. Thumbnails and on-screen OCR avoid those spans. The `comments`
  enrichment feature OCRs about one frame per second of sheet, keeps only frames where a
  sheet header or input box is visible, and stops after two misses on a false candidate.
- **Comments are text only.** Header lines (handle + time + badges), interface and
  "2d ago Reply" lines, like counts in the right-hand column, and @mentions are removed.
  Layout rule: a comment block opens with whoever wrote it, so when no handle header opened
  the block (TikTok display names, inline "handle text" layouts) its first line is dropped
  whole. One-word comments are dropped because a bare handle looks the same; emoji-only
  comments are kept. Frames are never written to disk.
- **No picture of the comment list is ever written.** When every frame of a scene looks like
  the sheet, ingest stores no thumbnail and no image embedding. If OCR later shows it was
  not a sheet, the comments step makes them; if it was, nothing is made. A scene cut inside
  the comments hands that fake reel's comments to the nearest earlier real reel
  (`attached_comments`, recomputed on every run so reruns never double-count).
- **Order in Phase 2:** comments run before on-screen OCR, like counts, and ad detection,
  so those three only steer around confirmed sheets (and unchecked candidates), not
  candidates OCR already rejected.
- **Timestamps are real frame times, and frames are read exactly.** iPhone recordings have
  a variable frame rate. Scene and sheet times now come from each frame's own timestamp
  (which also corrects dwell on long recordings), and every single-frame read (thumbnails,
  on-screen OCR, comments, like counts, ads) goes through `mirror/utils/frames.py`, which
  uses ffmpeg's accurate input seek. OpenCV's seek landed up to several seconds off on a
  VFR test clip; ffmpeg lands on the frame shown at that time or the next one, about 50 ms
  per read. OpenCV remains the fallback when ffmpeg is missing.
- **Residual risk in comment text:** if OCR misses both a commenter's header line and the
  "Reply" line above it, that commenter's display name can join the previous comment's
  text. Handles are still caught by the @-scrub and the header rule; display names are not.
  Check a few stored comments after the first real sessions (`mirror enrich comments`
  prints counts; the dashboard shows them under "What came back").
- **OCR reads English and Spanish** (`easyocr.Reader(["en", "es"])`, the Latin-script
  model), for on-screen text and comments alike.
- **Failure handling in the watcher.** Comment reading needs the video, so its failure keeps
  the video like any other enrichment failure. Discourse embedding reads only the database,
  so its failure is recorded in the session metadata and never keeps the video; rerun with
  `mirror enrich discourse`.

## Known limitations (documented, not solved)

- Adding a CLIP text vector to an image vector (text weight 0.5) mixes two modalities that
  sit apart in CLIP's space, so waves may partly split into reels with text and reels
  without it. Check this on real feeds; `mirror waves compute --text-weight 0` clusters on
  images alone for comparison.
- The stray demotion rule was tuned on synthetic data only.
- Wave IDs are not stable across runs, so `mirror waves rename` labels apply to one run.
  Post-MVP: match each new wave to the previous run's waves by centroid similarity and
  carry the human label over.
- Rewatches are not detectable from a single-pass phone recording.
- Phone like counts come from OCR and are noisier than the browser's DOM counts.
- Scene detection can split one reel or merge two; threshold tuning is a separate task.
- Comment sheet thresholds and markers (`comment_sheet:` in `ui_zones.yaml`) are a first
  guess, tested on synthetic recordings only. Calibrate on a real recording of Instagram and
  TikTok with the comments open, in both dark and light mode.
- The discourse model could not be downloaded in the build environment; every test fakes
  it. The first real run downloads it (~470 MB) and is the first time it runs for real.
- MirrorGlass does not capture comments; the browser path contributes captions only.

## Fixed along the way

- `mirror/db/migrate.py` indexed `reel_audio(audio_cluster_id)`, a column that does not
  exist, so `run_migrations()` always reported failure. It now indexes `cluster_id`.
- The CLI forces UTF-8 output on Windows so Rich does not crash on cp1252 consoles.
- The Waves page avoids `st.image(use_container_width=...)`, which older Streamlit versions
  allowed by `pyproject.toml` (>= 1.28) do not accept.
