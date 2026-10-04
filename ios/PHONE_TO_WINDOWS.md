# Phone to Windows: Mirror setup

Your phone records Instagram. iCloud carries the recording to your laptop. Mirror
turns it into thumbnails, embeddings, and text, then deletes the video.

Nothing here needs a Mac.

---

## On the phone (once)

1. **Turn on Screen Recording in Control Center.**
   Settings → Control Center → add **Screen Recording**.

2. **Create the inbox folder.**
   Files app → iCloud Drive → new folder **Mirror** → inside it, new folder **inbox**.

3. **Set up the reminder automation and the send shortcut.**
   Both are in [`SHORTCUTS.md`](SHORTCUTS.md).
   iOS does not let a shortcut or automation start a screen recording, so you start it
   yourself from Control Center. The automation only reminds you.

4. **Set up a Focus for scrolling.**
   Settings → Focus → Do Not Disturb (or a new Focus called "Mirror").
   Notification banners would otherwise be recorded: other people's messages end up in
   the data, and a banner sliding in can look like a new reel and split one in two.

## On the laptop (once)

5. **Install iCloud for Windows** (Microsoft Store) and sign in. Turn on **iCloud Drive**.
   Your inbox appears at `C:\Users\<you>\iCloudDrive\Mirror\inbox`.
   Right-click the **Mirror** folder in File Explorer → **Always keep on this device**, so
   new recordings download right away instead of waiting as cloud placeholders.

6. **Start the watcher.**
   ```
   mirror watch -p me
   ```
   It finds the iCloud inbox on its own (pass `--inbox <folder>` to use another one). Leave
   it running while you scroll, or start it later: it processes whatever is already waiting.

## Every session

1. Turn on your scrolling Focus.
2. Control Center → **Screen Recording** → wait for the countdown → open Instagram.
3. Scroll. Keep Instagram's sound on (the transcript and audio mood need it). Leave the
   microphone off. Open the comments whenever you would anyway: Mirror reads them as text
   (never who wrote them) and attaches them to that reel. Scrolling through the comment
   list gives it more to read.
4. Stop the recording (tap the red indicator at the top of the screen → Stop).
5. Run **Send to Mirror** (Shortcut 2). It copies the recording to the inbox and deletes it
   from Photos.

On the laptop the watcher then ingests, enriches (including reading any comments you
opened), embeds the text for both layers, and deletes the video.
It prints one line when the video is gone. If anything in enrichment failed, it keeps the
video in the `archive` folder next to the inbox and says why.

## After a few sessions

```
mirror waves compute -p me
mirror dashboard
```

`compute` builds both layers: visual waves (what reels look like) and discourse waves
(what they say: speech, on-screen text, captions). The Waves page switches between them,
and its "Look × message" table shows where they part. Phone sessions are labeled `phone`
next to MirrorGlass sessions labeled `browser`, clustered into the same waves. The phone app and the laptop browser probably run
different recommendation logic for the same account, so use the source filter to compare.

## Photos keeps deleted videos for 30 days

Deleting a recording in Photos moves it to **Recently Deleted**, and if iCloud Photos is on
it stays in iCloud for those 30 days too. To discard it for real:
Photos → Albums → **Recently Deleted** → Select → Delete All.

## If OCR picks up Instagram's own UI text

Mirror masks screen regions that hold app chrome (status bar, tab bar, like/share buttons)
before OCR. The regions are in `mirror/enrich/config/ui_zones.yaml`, and **their defaults
were written for the iPhone 14/15 layout.** They have not been checked against real Reels
frames from your phone yet. Two things to check on your first session:

- If the OCR text is full of "Reels", "Follow", tab labels, or battery percentages, adjust
  the zones for your phone and note the model in the file.
- On Reels the creator's handle sits at the **bottom left**, above the caption, and the
  default `account_info` zone masks the **top left**. Handles that OCR reads without an
  `@` are not scrubbed. Mirror analyzes motifs and discourses, never individual people, so
  if you see handles in `mirror enrich text-clip` output, add a zone over that area.

## Known limitations

- Rewatches are not detectable from a single-pass recording.
- Like counts come from OCR and are noisier than MirrorGlass's DOM counts.
- Scene detection can split one reel into two or merge two into one.
