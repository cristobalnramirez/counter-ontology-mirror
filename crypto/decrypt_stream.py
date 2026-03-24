#!/usr/bin/env python3
"""
Streaming decryption for MirrorCapture hybrid-encrypted files (.encrypted).

File format (MRCP v1):
  [4 bytes]  magic "MRCP"
  [1 byte]   version (0x01)
  [4 bytes]  sealed key length (big-endian uint32)
  [N bytes]  sealed box containing 32-byte symmetric key
  [24 bytes] xchacha20poly1305 secretstream header
  [...]      secretstream chunks (64KB plaintext + 17 bytes AEAD overhead each)
             last chunk tagged as TAG_FINAL

Usage:
  python crypto/decrypt_stream.py keygen [--out data/keys/researcher]
  python crypto/decrypt_stream.py decrypt <input.encrypted> <output.mp4> [--key data/keys/researcher.key]
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import nacl.utils
from nacl.public import PrivateKey, PublicKey, SealedBox
from nacl.bindings import (
    crypto_secretstream_xchacha20poly1305_ABYTES,
    crypto_secretstream_xchacha20poly1305_HEADERBYTES,
    crypto_secretstream_xchacha20poly1305_TAG_MESSAGE,
    crypto_secretstream_xchacha20poly1305_TAG_FINAL,
    crypto_secretstream_xchacha20poly1305_init_pull,
    crypto_secretstream_xchacha20poly1305_pull,
    crypto_secretstream_xchacha20poly1305_KEYBYTES,
)

MAGIC = b"MRCP"
VERSION = 0x01
CHUNK_PLAINTEXT_SIZE = 64 * 1024  # 64 KB
CHUNK_CIPHERTEXT_SIZE = CHUNK_PLAINTEXT_SIZE + crypto_secretstream_xchacha20poly1305_ABYTES


def keygen(out_prefix: str) -> None:
    """Generate a NaCl keypair and write hex-encoded files.

    These are hex-encoded keys for use with the iOS MirrorCapture app.
    (The existing crypto/keys.py uses base64 — these are separate keypairs
    for the Firebase remote-collection flow.)
    """
    sk = PrivateKey.generate()
    pk = sk.public_key

    pub_path = Path(f"{out_prefix}.pub")
    key_path = Path(f"{out_prefix}.key")

    pub_path.parent.mkdir(parents=True, exist_ok=True)

    pub_path.write_text(pk.encode().hex() + "\n")
    key_path.write_text(sk.encode().hex() + "\n")

    print(f"Public key:  {pub_path}  ({pk.encode().hex()})")
    print(f"Private key: {key_path}")
    print(f"\nPaste the public key hex into CryptoService.swift:")
    print(f'  static let researcherPublicKeyHex = "{pk.encode().hex()}"')


def load_private_key(key_path: str | Path) -> PrivateKey:
    """Load a hex-encoded private key from file."""
    raw = Path(key_path).read_text().strip()
    return PrivateKey(bytes.fromhex(raw))


def decrypt_file(
    input_path: str | Path,
    output_path: str | Path,
    private_key: PrivateKey,
) -> None:
    """Decrypt an MRCP v1 encrypted file using streaming decryption."""
    input_path = Path(input_path)
    output_path = Path(output_path)

    with open(input_path, "rb") as fin:
        # 1. Validate magic + version
        magic = fin.read(4)
        if magic != MAGIC:
            raise ValueError(f"Bad magic: expected {MAGIC!r}, got {magic!r}")

        ver = struct.unpack("B", fin.read(1))[0]
        if ver != VERSION:
            raise ValueError(f"Unsupported version: {ver}")

        # 2. Read sealed key
        sealed_key_len = struct.unpack(">I", fin.read(4))[0]
        sealed_key = fin.read(sealed_key_len)
        if len(sealed_key) != sealed_key_len:
            raise ValueError("Truncated sealed key")

        # 3. Unseal the symmetric key
        box = SealedBox(private_key)
        symmetric_key = box.decrypt(sealed_key)
        if len(symmetric_key) != crypto_secretstream_xchacha20poly1305_KEYBYTES:
            raise ValueError(f"Bad symmetric key length: {len(symmetric_key)}")

        # 4. Read secretstream header
        header = fin.read(crypto_secretstream_xchacha20poly1305_HEADERBYTES)
        if len(header) != crypto_secretstream_xchacha20poly1305_HEADERBYTES:
            raise ValueError("Truncated stream header")

        # 5. Initialize pull state
        state = crypto_secretstream_xchacha20poly1305_init_pull(header, symmetric_key)

        # 6. Stream-decrypt chunks
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as fout:
            while True:
                chunk = fin.read(CHUNK_CIPHERTEXT_SIZE)
                if not chunk:
                    break

                plaintext, tag = crypto_secretstream_xchacha20poly1305_pull(state, chunk)
                fout.write(plaintext)

                if tag == crypto_secretstream_xchacha20poly1305_TAG_FINAL:
                    break

    print(f"Decrypted: {input_path} -> {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Decrypt MirrorCapture encrypted recordings"
    )
    sub = parser.add_subparsers(dest="command")

    kg = sub.add_parser("keygen", help="Generate researcher keypair (hex-encoded, for iOS flow)")
    kg.add_argument("--out", default="data/keys/researcher",
                    help="Output prefix (default: data/keys/researcher)")

    dec = sub.add_parser("decrypt", help="Decrypt an encrypted file")
    dec.add_argument("input", help="Path to .encrypted file")
    dec.add_argument("output", help="Output .mp4 path")
    dec.add_argument("--key", default="data/keys/researcher.key",
                     help="Path to hex-encoded private key file")

    args = parser.parse_args()

    if args.command == "keygen":
        keygen(args.out)
    elif args.command == "decrypt":
        sk = load_private_key(args.key)
        decrypt_file(args.input, args.output, sk)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
