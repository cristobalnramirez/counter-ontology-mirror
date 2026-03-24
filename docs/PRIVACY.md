# Privacy Architecture

## Principle

**"I architecturally cannot look at your raw data."**

This is not "trust me I won't look." This is a system design where the researcher physically cannot access participants' raw video. Only processed, structured output crosses the trust boundary. The ethics are enforced by cryptography, not promises.

## Trust Model

```
Participant's Device                    Researcher's Machine
─────────────────────                   ────────────────────
Screen recording
    ↓
Encrypt with participant's
public key (NaCl sealed box)
    ↓
Process locally:
  • Frame extraction
  • CLIP classification
  • Engagement metrics
    ↓
Structured output only:     ──────→     Receives ONLY:
  • Tags per reel                         • Content tags
  • Dwell times                           • Dwell times
  • Engagement levels                     • Engagement levels
  • CLIP embeddings                       • Embeddings
  NO images                               NO images
  NO frames                               NO frames
  NO audio                                NO audio
  NO text from posts                      NO text from posts
  NO usernames viewed                     NO usernames viewed
    ↓
Raw video: encrypted
or deleted
```

## Encryption

### Algorithm

NaCl sealed boxes via PyNaCl (libsodium underneath).

- **Sealed box**: Encrypts with recipient's public key. Only the corresponding private key can decrypt.
- **No shared secrets**: The sender (encryption side) doesn't need a private key. The recipient (decryption side) doesn't need the sender's key.
- **Forward secrecy**: Each sealed box encryption uses an ephemeral keypair internally.

### Key Management

1. Participant runs `mirror setup participant` on their device
2. This generates an X25519 keypair:
   - **Private key**: Saved to `data/keys/<participant_id>/<participant_id>.private.key`
   - **Public key**: Saved to `data/keys/<participant_id>/<participant_id>.public.key`
3. Private key NEVER leaves the participant's device
4. Public key is shared with the researcher (for optional encrypted video transfer)

### Key Loss

If a participant loses their private key, their encrypted videos are unrecoverable. This is a feature, not a bug. There is no key recovery mechanism. There is no backdoor.

## What Data Exists

### On the participant's device

- Raw screen recordings (encrypted or deleted after processing)
- Their private key
- Optionally: the full Mirror database with their data

### On the researcher's machine

- Structured session data (JSON):
  - Content tags per reel (e.g., "dance", "comedy", "politics")
  - Dwell time per reel
  - Engagement level (skip/low/medium/high)
  - CLIP embeddings (512-dimensional vectors — cannot be reversed to images)
  - Timestamps
- Algorithmic profiles
- No images. No frames. No thumbnails. No audio. No text from posts. No usernames.

### `mirror audit`

Run `mirror audit` at any time to see exactly what data exists on the machine, for which participants, and in what form. This is not hidden. Transparency is a design requirement.

## Data Deletion

### Per-participant

```bash
mirror wipe --participant friend_1
```

Deletes ALL data for that participant from the researcher's machine. The participant deletes encrypted files on their own device. Gone.

### Nuclear option

```bash
mirror wipe
```

Deletes all data for all participants. Clears database. Removes all session files, frames, profiles.

### No retention

There is no minimum retention period. There is no "are you sure?" dialog repeated five times. One command. Respect the user's autonomy.

## API Calls

By default, the tool makes NO network calls. Everything runs local:
- CLIP: local model (open_clip, ViT-B/32)
- Embeddings: local model (sentence-transformers, all-MiniLM-L6-v2)
- Clustering: local (UMAP + HDBSCAN)
- Storage: local SQLite

The only optional network call is to the Claude API for generating natural-language profile descriptions and shock recommendations. This is:
- **Opt-in**: Requires `pip install counter-ontology-mirror[api]` and an API key
- **Flagged**: The tool warns before every API call: "This will send content descriptions (not images) to Anthropic's API. Proceed? [y/N]"
- **Replaceable**: Can use Ollama + local LLM instead

## Multi-User Privacy

- Each participant's data is isolated in the database (participant_id foreign key)
- No cross-participant data aggregation without explicit consent
- No data export without explicit action
- No "sharing" features. This is not a social platform.

## What This Tool Does NOT Do

- Scrape any platform
- Access any API without the user's explicit action
- Phone home
- Collect telemetry
- Track usage
- Store data in the cloud
- Create accounts
- Share data between participants by default
- Record anyone other than the user running it

## Threat Model

This tool assumes:
1. The participant's device may be compromised → encryption at rest
2. The researcher may be untrustworthy → structured output only, no raw data
3. The network may be monitored → no network calls by default
4. The tool itself may be inspected → open source, auditable
5. The data may be subpoenaed → `mirror wipe` exists, and deleted data is unrecoverable
