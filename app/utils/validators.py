"""Input validation helpers.

Kept dependency-free (no third-party validator) so validation behaves the same
on every platform and is trivial to unit test.
"""

from __future__ import annotations

import re
import hashlib

# Pragmatic email pattern: rejects obviously malformed input while accepting
# the shapes real users type.  Domain-level verification is out of scope.
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[a-zA-Z]{2,}$")

# Bitcoin identifiers.
_TXID_RE = re.compile(r"^[0-9a-fA-F]{64}$")

# Base58Check (legacy P2PKH/P2SH) and Bech32/Bech32m (SegWit v0/v1+).
_BASE58_ADDRESS_RE = re.compile(r"^[13][a-km-zA-HJ-NP-Z1-9]{25,34}$")
_BECH32_ADDRESS_RE = re.compile(r"^(bc1|tb1|bcrt1)[a-z0-9]{8,87}$")


def is_valid_email(email: str | None) -> bool:
    return bool(email) and bool(_EMAIL_RE.match(email.strip()))


def normalise_email(email: str | None) -> str:
    """Lower-case and trim an email so lookups are case-insensitive."""
    return (email or "").strip().lower()


def is_valid_txid(txid: str | None) -> bool:
    """A Bitcoin TxID is 64 hexadecimal characters."""
    return bool(txid) and bool(_TXID_RE.match(txid.strip()))


def is_valid_bitcoin_address(address: str | None) -> bool:
    """Validate the common mainnet/testnet address encodings.

    This is a *format* check only.  It does not prove that an address exists on
    chain or is controlled by anyone.
    """
    if not address:
        return False
    value = address.strip()
    if _BASE58_ADDRESS_RE.match(value):
        return _valid_base58check(value)
    if _BECH32_ADDRESS_RE.match(value.lower()):
        return _valid_bech32(value)
    return False


_BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"


def _valid_base58check(value: str) -> bool:
    alphabet = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
    number = 0
    for char in value:
        index = alphabet.find(char)
        if index < 0:
            return False
        number = number * 58 + index
    decoded = number.to_bytes((number.bit_length() + 7) // 8, "big") if number else b""
    decoded = b"\0" * (len(value) - len(value.lstrip("1"))) + decoded
    if len(decoded) < 25:
        return False
    payload, checksum = decoded[:-4], decoded[-4:]
    return hashlib.sha256(hashlib.sha256(payload).digest()).digest()[:4] == checksum


def _polymod(values: list[int]) -> int:
    generators = (0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)
    checksum = 1
    for value in values:
        top = checksum >> 25
        checksum = ((checksum & 0x1FFFFFF) << 5) ^ value
        for index, generator in enumerate(generators):
            if ((top >> index) & 1):
                checksum ^= generator
    return checksum


def _valid_bech32(value: str) -> bool:
    if value != value.lower() and value != value.upper():
        return False
    value = value.lower()
    if ":" in value:
        return False
    separator = value.rfind("1")
    if separator < 1 or separator + 7 > len(value):
        return False
    prefix = value[:separator]
    if prefix not in {"bc", "tb", "bcrt"}:
        return False
    encoded = value[separator + 1:]
    if any(char not in _BECH32_CHARSET for char in encoded):
        return False
    values = [_BECH32_CHARSET.find(char) for char in encoded]
    hrp_expanded = [ord(char) >> 5 for char in prefix]
    hrp_expanded += [0]
    hrp_expanded += [ord(char) & 31 for char in prefix]
    result = _polymod(hrp_expanded + values)
    return result in {1, 0x2BC830A9}
