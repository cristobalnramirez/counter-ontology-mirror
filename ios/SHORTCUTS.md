# Mirror iOS Shortcuts

**iOS does not let a shortcut or an automation start or stop a screen recording.**
Screen Recording is not exposed as a Shortcuts action, and Siri sends you to Control Center
instead (still true on iOS 26). Starting the recording is always one tap in Control Center.
What Shortcuts can do is remind you, and move the finished recording to Mirror.

Action names below can differ slightly between iOS versions.

---

## Shortcut 1: "Mirror Remind" (automation)

Fires every time Instagram opens so you don't forget to record.

1. Shortcuts → **Automation** → **+** → **App** → choose **Instagram** → **Is Opened**
2. **Run Immediately** (not "Run After Confirmation"), turn off "Notify When Run"
3. Add action **Show Notification**:
   `Recording? Control Center → Screen Recording. Focus on.`

Turn it off once recording is a habit.

## Shortcut 2: "Send to Mirror" (run it after each session)

Copies the newest recording to `iCloud Drive/Mirror/inbox/` with a name Mirror can read the
session time from, then removes it from Photos.

1. **Find Photos**
   - Filter: **Media Type** is **Video**
   - Filter: **Creation Date** is in the last **2 hours** (so it never grabs an old video)
   - Sort by **Creation Date**, **Latest First**, **Limit** 1
2. **Get Details of Photos**: **Creation Date** of the Photos from step 1 (when the
   recording started, not when you run this shortcut; Mirror uses it as the session time)
3. **Format Date**: the Creation Date, Date Format **Custom**, `yyyy-MM-dd'T'HH-mm-ss`
   (dashes, not colons: Windows cannot store colons in file names, so iCloud for Windows
   would fail to sync a name like `20:15:03`)
4. **Set Name** of the Photos from step 1 to `mirror_session_` + Formatted Date + `.mp4`
5. **Save File** (the renamed file): turn off **Ask Where to Save**, set the destination
   folder to iCloud Drive → **Mirror** → **inbox**
6. **Delete Photos**: the Photos from step 1 (iOS asks you to confirm each time)
7. **Show Notification**: `Sent to Mirror`

Add it to the Home Screen or the share sheet so it's one tap away.

Deleted videos sit in Photos' **Recently Deleted** album for 30 days. Empty it to discard
them for real (Photos → Albums → Recently Deleted → Select → Delete All).

If you skip Shortcut 2 and save recordings to the inbox another way, iOS's default name
(`RPReplay_Final<number>.mp4`) also works: Mirror reads the session time from it.

---

## MirrorLite (parked)

MirrorLite, the personal broadcast-extension app in `ios/MirrorLite/`, needs Xcode on a Mac to
install. The broadcast extension cannot be started by a shortcut either; it is started from
Control Center's broadcast picker (long-press Screen Recording, choose MirrorLite). The
built-in recording path above does not need it.
