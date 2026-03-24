# Ethics

## What This Document Is

This is an IRB-style ethics documentation for the Counter-Ontology Mirror research tool. Even though this is an independent research project (not affiliated with a university), the ethical standards should be at least as rigorous as institutional research.

## Consent

### Informed Consent

Every participant must understand, before contributing any data:

1. **What is collected**: Screen recordings of their own social media use, processed into structured content tags and engagement metrics.
2. **What is NOT collected**: No raw images, frames, audio, post text, or usernames of accounts they view are retained by the researcher.
3. **How data is processed**: Locally on their device, using CLIP vision model and engagement analysis.
4. **What the researcher receives**: Only structured output — content categories, dwell times, engagement levels, and embeddings.
5. **How data is stored**: Locally on the researcher's machine. SQLite database. No cloud. No sync.
6. **How data is protected**: NaCl sealed box encryption. Participant holds the only decryption key.
7. **Right to deletion**: Participant can request deletion at any time. `mirror wipe --participant <id>` removes all their data. No questions. No delay. No retention period.
8. **Right to withdraw**: Participant can withdraw from the study at any time. All their data will be deleted upon request.

### Ongoing Consent

Consent is not a one-time event. Participants should be reminded at reasonable intervals:
- What data has been collected from them (`mirror audit`)
- That they can delete it at any time
- That they can withdraw entirely

## Data Handling

### Minimization

Only the minimum necessary data is collected and retained:
- Content tags (not raw content)
- Engagement metrics (not behavioral surveillance)
- CLIP embeddings (not reversible to images)
- Timestamps (for temporal pattern analysis)

### Retention

- No minimum retention period
- Data deleted upon participant request
- Raw video should be deleted after processing (default behavior)
- Encrypted videos: participant controls deletion via their private key

### Access Control

- Researcher cannot access raw video (sealed box encryption)
- Each participant's data is isolated
- No cross-participant aggregation without explicit consent

## Risks

### To Participants

1. **Self-surveillance discomfort**: Seeing your algorithmic profile may cause distress, especially shadow profile items about consumption patterns, insecurities, or attention vulnerabilities.
   - **Mitigation**: Clear warnings. The shadow profile section is explicitly labeled. Participants can skip it.

2. **Screen recording captures unintended content**: Notifications, messages, or other apps may appear in recordings.
   - **Mitigation**: Documentation clearly warns about this. Encourage Do Not Disturb mode during recording. Raw video is encrypted and deleted after processing.

3. **Privacy of people in viewed content**: Screen recordings capture content created by others.
   - **Mitigation**: No raw content is retained. Only classified tags and engagement metrics survive processing. No usernames, faces, or post content is stored.

4. **Data breach**: Despite encryption, the structured data itself could be compromising.
   - **Mitigation**: `mirror wipe` for immediate deletion. Structured data contains no PII. Embeddings are not human-readable. Tags are generic categories, not specific content.

### To Researchers

1. **Legal risk**: Recording platform content may violate Terms of Service.
   - **Mitigation**: Users record their own screens on their own devices. This is personal data collection, not scraping. The tool never accesses platform APIs or servers.

2. **Misuse**: The tool could theoretically be used to profile others without consent.
   - **Mitigation**: The tool is designed for self-analysis. Multi-participant use requires explicit setup per participant. Documentation emphasizes consent requirements.

## Scope

This tool is for:
- Self-analysis of your own algorithmic profile
- Consensual research with willing participants
- Educational demonstrations (with consent)
- Privacy advocacy and counter-surveillance research

This tool is NOT for:
- Profiling others without their knowledge or consent
- Corporate surveillance
- Law enforcement
- Advertising or marketing optimization
- Stalking or harassment

## Reporting

If you discover a privacy vulnerability in this tool, please report it directly. Do not disclose publicly until the issue is resolved.

## Review

This ethics documentation should be reviewed and updated:
- When new data collection methods are added
- When the tool's capabilities change significantly
- When new participants join
- Annually at minimum
