# Mirror iOS Shortcuts (companion to MirrorLite)

ReplayKit broadcast extensions CANNOT be started programmatically — Apple requires the user to tap the system broadcast picker. So a Shortcut can't fully automate recording. But it can reduce friction in two places:

## Shortcut 1: "Mirror Remind" (Personal Automation)

**Trigger:** When Instagram is opened
**Actions:**
1. Show notification: "🪞 Start Mirror broadcast from Control Center"
2. (Optional) Wait 1 second → Open Control Center (not possible via Shortcuts — just the reminder is enough)

**Purpose:** You WILL forget to start the broadcast. This fires every time Instagram opens until it becomes habit. After a week, disable it.

**Setup:** Settings → Shortcuts → Automation → + → App → Instagram → Is Opened → Run Immediately (no confirmation)

## Shortcut 2: "Mirror Capture Complete" (manual trigger, add to home screen)

**Trigger:** Run from home screen widget or share sheet
**Actions:**
1. Get latest screen recording from Photos (filter: last 30 min, media type: video, sort by creation date)
2. Copy to iCloud Drive → Mirror/inbox/
3. Rename to: `mirror_session_[Current Date ISO8601].mp4`
4. Show notification: "📤 Session saved to Mirror inbox"
5. (Optional) Delete from Photos to save space

**Purpose:** Fallback for when iCloud Drive auto-save from the app isn't working, or if you end up using iOS built-in screen recording instead of the broadcast extension for a quick session.

## Shortcut 3: "Quick Scroll Session" (widget)

**Trigger:** Home screen widget tap
**Actions:**
1. Start screen recording (iOS built-in — NOT the broadcast extension)
2. Wait 300 seconds (5 minutes — adjustable)
3. Stop screen recording
4. Run Shortcut 2 ("Mirror Capture Complete")

**Purpose:** Quick-and-dirty capture without opening MirrorLite. Uses iOS built-in screen recording which IS controllable from Shortcuts (unlike broadcast extensions). Limitation: captures everything including notifications and status bar. The MirrorLite broadcast extension is cleaner, but this works as a backup or for lazy sessions.

**Note:** iOS built-in screen recording from Shortcuts DOES capture audio from apps (Instagram's audio track) but does NOT capture microphone audio unless you toggle it on. App audio is what we want.
