"""
mirror ingest pull — Pull encrypted recordings from Firebase Storage,
decrypt them, and move to data/incoming/{participant}/.

Requires:
  - google-cloud-storage
  - PyNaCl
  - GOOGLE_APPLICATION_CREDENTIALS env var or `gcloud auth application-default login`
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from rich.console import Console

from crypto.decrypt_stream import decrypt_file, load_private_key

console = Console()

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INCOMING_DIR = DATA_DIR / "incoming"
PULLED_MARKER_DIR = DATA_DIR / ".pulled"


def already_pulled(blob_name: str) -> bool:
    marker = PULLED_MARKER_DIR / blob_name.replace("/", "_")
    return marker.exists()


def mark_pulled(blob_name: str) -> None:
    PULLED_MARKER_DIR.mkdir(parents=True, exist_ok=True)
    marker = PULLED_MARKER_DIR / blob_name.replace("/", "_")
    marker.touch()


def pull(
    bucket_name: str,
    key_path: str = "data/keys/researcher.key",
    dry_run: bool = False,
) -> dict:
    """Pull all new encrypted recordings, decrypt, and organize."""
    from google.cloud import storage as gcs

    private_key = load_private_key(key_path)

    client = gcs.Client()
    bucket = client.bucket(bucket_name)
    blobs = list(bucket.list_blobs(prefix="recordings/"))

    encrypted_blobs = [b for b in blobs if b.name.endswith(".encrypted")]
    new_blobs = [b for b in encrypted_blobs if not already_pulled(b.name)]

    if not new_blobs:
        console.print("[dim]No new recordings to pull.[/dim]")
        return {"pulled": 0, "failed": 0}

    console.print(f"Found [bold]{len(new_blobs)}[/bold] new recording(s).")

    pulled = 0
    failed = 0

    for blob in new_blobs:
        # Parse path: recordings/{participant_id}/{timestamp}.encrypted
        parts = blob.name.split("/")
        if len(parts) < 3:
            console.print(f"  [yellow]Skipping malformed path: {blob.name}[/yellow]")
            continue

        participant_id = parts[1]
        filename = parts[2].replace(".encrypted", ".mp4")

        if dry_run:
            console.print(f"  [dim][dry-run][/dim] {blob.name} -> {participant_id}/{filename}")
            continue

        console.print(f"  Pulling: {blob.name}")

        with tempfile.NamedTemporaryFile(suffix=".encrypted", delete=False) as tmp:
            tmp_path = tmp.name
            blob.download_to_filename(tmp_path)

        out_dir = INCOMING_DIR / participant_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename

        try:
            decrypt_file(tmp_path, out_path, private_key)
            mark_pulled(blob.name)
            console.print(f"    -> {out_path}")
            pulled += 1
        except Exception as e:
            console.print(f"    [red]FAILED: {e}[/red]")
            failed += 1
        finally:
            os.unlink(tmp_path)

    console.print(f"\n[bold green]Done.[/bold green] Pulled: {pulled}, Failed: {failed}")
    return {"pulled": pulled, "failed": failed}
