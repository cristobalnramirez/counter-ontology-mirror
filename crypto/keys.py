"""
Key generation and management for participant privacy.

Principle: "I architecturally cannot look at your raw data."

Each participant generates a keypair. The private key NEVER leaves their device.
The researcher receives only the public key (for optional encrypted transfer)
and structured output (tags, embeddings, engagement metrics — never raw frames).

Uses NaCl sealed boxes: encrypt with public key, only private key can decrypt.
No shared secrets. No key exchange. No trust required.
"""

import json
from pathlib import Path

from nacl.public import PrivateKey, PublicKey, SealedBox
from nacl.encoding import Base64Encoder


def generate_keypair() -> dict:
    """Generate a new keypair for a participant.

    Returns dict with base64-encoded keys.
    The private key STAYS ON THE PARTICIPANT'S DEVICE.
    The public key is shared with the researcher.
    """
    private_key = PrivateKey.generate()
    public_key = private_key.public_key

    return {
        "private_key": private_key.encode(Base64Encoder).decode("ascii"),
        "public_key": public_key.encode(Base64Encoder).decode("ascii"),
    }


def save_keypair(keypair: dict, output_dir: Path, participant_id: str) -> dict:
    """Save keypair to files. Private key file should NEVER be shared.

    Returns paths to the saved files.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    private_path = output_dir / f"{participant_id}.private.key"
    public_path = output_dir / f"{participant_id}.public.key"

    private_path.write_text(keypair["private_key"])
    public_path.write_text(keypair["public_key"])

    # Restrict permissions on private key (best effort on Windows)
    try:
        private_path.chmod(0o600)
    except OSError:
        pass

    return {
        "private_key_path": str(private_path),
        "public_key_path": str(public_path),
    }


def load_public_key(path: Path) -> PublicKey:
    """Load a participant's public key from file."""
    key_b64 = Path(path).read_text().strip()
    return PublicKey(key_b64.encode("ascii"), Base64Encoder)


def load_private_key(path: Path) -> PrivateKey:
    """Load a participant's private key from file. Only they should have this."""
    key_b64 = Path(path).read_text().strip()
    return PrivateKey(key_b64.encode("ascii"), Base64Encoder)


def encrypt_bytes(data: bytes, public_key: PublicKey) -> bytes:
    """Encrypt data so only the holder of the corresponding private key can decrypt.

    Uses NaCl SealedBox: anonymous sender, only recipient can open.
    """
    box = SealedBox(public_key)
    return box.encrypt(data)


def decrypt_bytes(encrypted: bytes, private_key: PrivateKey) -> bytes:
    """Decrypt data with participant's private key."""
    box = SealedBox(private_key)
    return box.decrypt(encrypted)


def encrypt_file(input_path: Path, output_path: Path, public_key: PublicKey) -> Path:
    """Encrypt a file. Only the participant can decrypt it.

    WARNING: Loads entire file into memory. For large videos,
    use streaming.encrypt_file_chunked instead.
    """
    data = Path(input_path).read_bytes()
    encrypted = encrypt_bytes(data, public_key)
    Path(output_path).write_bytes(encrypted)
    return Path(output_path)


def decrypt_file(input_path: Path, output_path: Path, private_key: PrivateKey) -> Path:
    """Decrypt a file with the participant's private key."""
    encrypted = Path(input_path).read_bytes()
    decrypted = decrypt_bytes(encrypted, private_key)
    Path(output_path).write_bytes(decrypted)
    return Path(output_path)
