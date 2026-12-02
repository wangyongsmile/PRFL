"""Research transport fixture: RFC 9180 Auth HPKE with pinned X25519 keys.

Suite 32/1/1. Each envelope uses a fresh ephemeral key and exactly one Seal.
Uses cryptography for X25519, HKDF-Expand and AES-GCM. Not a network service,
PKI, persistent replay ledger, VSS, active-security proof or audited crypto SDK.
Key generation and production-facing seal() have no deterministic RNG option.
Private low-level helpers accept fixture keys solely for RFC vector validation.
"""
from __future__ import annotations

import hashlib
import hmac
import math
import threading
from dataclasses import dataclass, field

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDFExpand

KEM_SUITE = b"KEM\x00\x20"
HPKE_SUITE = b"HPKE\x00\x20\x00\x01\x00\x01"
SUITE = (32, 1, 1)
PRIMES = {2**31 - 1, 2**61 - 1, 2**127 - 1}
MAX_ELEMENTS = 1_000_000


class DeliveryError(ValueError):
    pass


def public_bytes(key: X25519PublicKey) -> bytes:
    return key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def _extract(salt: bytes, label: bytes, ikm: bytes, suite: bytes) -> bytes:
    return hmac.new(salt or bytes(32), b"HPKE-v1" + suite + label + ikm, hashlib.sha256).digest()


def _expand(prk: bytes, label: bytes, info: bytes, length: int, suite: bytes) -> bytes:
    if not 0 <= length <= 255 * 32:
        raise DeliveryError("invalid HKDF output length")
    labeled = length.to_bytes(2, "big") + b"HPKE-v1" + suite + label + info
    return HKDFExpand(algorithm=hashes.SHA256(), length=length, info=labeled).derive(prk)


def _kem_extract_expand(dh: bytes, context: bytes) -> bytes:
    prk = _extract(b"", b"eae_prk", dh, KEM_SUITE)
    return _expand(prk, b"shared_secret", context, 32, KEM_SUITE)


def _auth_encap(sender: X25519PrivateKey, recipient: X25519PublicKey,
                ephemeral: X25519PrivateKey) -> tuple[bytes, bytes]:
    enc = public_bytes(ephemeral.public_key())
    dh = ephemeral.exchange(recipient) + sender.exchange(recipient)
    context = enc + public_bytes(recipient) + public_bytes(sender.public_key())
    return enc, _kem_extract_expand(dh, context)


def _auth_decap(recipient: X25519PrivateKey, sender: X25519PublicKey, enc: bytes) -> bytes:
    ephemeral = X25519PublicKey.from_public_bytes(enc)
    dh = recipient.exchange(ephemeral) + recipient.exchange(sender)
    context = enc + public_bytes(recipient.public_key()) + public_bytes(sender)
    return _kem_extract_expand(dh, context)


def _key_schedule(shared: bytes, info: bytes) -> tuple[bytes, bytes, bytes]:
    psk_hash = _extract(b"", b"psk_id_hash", b"", HPKE_SUITE)
    info_hash = _extract(b"", b"info_hash", info, HPKE_SUITE)
    context = b"\x02" + psk_hash + info_hash
    secret = _extract(shared, b"secret", b"", HPKE_SUITE)
    return (_expand(secret, b"key", context, 16, HPKE_SUITE),
            _expand(secret, b"base_nonce", context, 12, HPKE_SUITE),
            _expand(secret, b"exp", context, 32, HPKE_SUITE))


def _nonce(base: bytes, sequence: int) -> bytes:
    if type(sequence) is not int or not 0 <= sequence < 2**96 - 1:
        raise DeliveryError("invalid HPKE sequence")
    return bytes(a ^ b for a, b in zip(base, sequence.to_bytes(12, "big")))


def _lp(value: bytes) -> bytes:
    return len(value).to_bytes(4, "big") + value


@dataclass(frozen=True)
class Context:
    """Typed, fixed-schema public context, supplied independently by receiver.

    batch names a fresh candidate attempt. sid/roster/selection are explicit
    'offline' markers before binding; online callers must supply real hashes.
    This fixture checks representation; protocol state decides authorization.
    """
    phase: str
    batch: str
    dealer: str
    owner: str
    sender: str
    recipient: str
    object_id: str
    holder: int
    prime: int
    shape: tuple[int, ...]
    sid: str = "offline"
    roster: str = "offline"
    selection: str = "offline"
    version: str = "PRFL-private-delivery-v1"

    def encode(self) -> bytes:
        names = (self.version, self.phase, self.batch, self.dealer, self.owner,
                 self.sender, self.recipient, self.object_id, self.sid,
                 self.roster, self.selection)
        if self.version != "PRFL-private-delivery-v1":
            raise DeliveryError("unsupported version")
        if any(type(s) is not str or not s or len(s.encode("utf-8")) > 4096 for s in names):
            raise DeliveryError("invalid context identifier")
        if type(self.holder) is not int or not 0 <= self.holder < 2**32:
            raise DeliveryError("invalid holder")
        if type(self.prime) is not int or self.prime not in PRIMES:
            raise DeliveryError("unsupported arithmetic field")
        if (type(self.shape) is not tuple or not 1 <= len(self.shape) <= 4
                or any(type(x) is not int or not 1 <= x <= MAX_ELEMENTS for x in self.shape)
                or math.prod(self.shape) > MAX_ELEMENTS):
            raise DeliveryError("invalid field shape")
        result = b"PRFLCTX\x01" + b"".join(_lp(s.encode("utf-8")) for s in names)
        result += self.holder.to_bytes(4, "big") + self.prime.to_bytes(16, "big")
        result += len(self.shape).to_bytes(1, "big")
        result += b"".join(x.to_bytes(4, "big") for x in self.shape)
        return result


def encode_field(values: tuple[int, ...], context: Context) -> bytes:
    context.encode()
    if len(values) != math.prod(context.shape):
        raise DeliveryError("field element count mismatch")
    if any(type(v) is not int or not 0 <= v < context.prime for v in values):
        raise DeliveryError("noncanonical field element")
    width = (context.prime.bit_length() + 7) // 8
    return b"".join(v.to_bytes(width, "big") for v in values)


def decode_field(data: bytes, context: Context) -> tuple[int, ...]:
    context.encode()
    width = (context.prime.bit_length() + 7) // 8
    if type(data) is not bytes or len(data) != math.prod(context.shape) * width:
        raise DeliveryError("field payload length mismatch")
    result = tuple(int.from_bytes(data[i:i + width], "big") for i in range(0, len(data), width))
    if any(v >= context.prime for v in result):
        raise DeliveryError("noncanonical field payload")
    return result


@dataclass(frozen=True)
class Envelope:
    context: bytes
    enc: bytes
    ciphertext: bytes
    suite: tuple[int, int, int] = SUITE

    def wire_bytes(self) -> bytes:
        return (b"PRFLENV\x01" + b"".join(x.to_bytes(2, "big") for x in self.suite)
                + _lp(self.context) + _lp(self.enc) + _lp(self.ciphertext))


@dataclass
class Endpoint:
    identity: str
    _private: X25519PrivateKey = field(repr=False)
    _pins: dict[str, bytes] = field(default_factory=dict, repr=False)
    _received_contexts: set[bytes] = field(default_factory=set, repr=False)
    _receive_lock: object = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def generate(cls, identity: str) -> "Endpoint":
        if type(identity) is not str or not identity:
            raise DeliveryError("invalid identity")
        return cls(identity, X25519PrivateKey.generate())

    @property
    def public_key(self) -> bytes:
        return public_bytes(self._private.public_key())

    def pin(self, identity: str, public_key: bytes) -> None:
        """Trusted registration hook, never called from an inbound envelope."""
        if type(identity) is not str or not identity or type(public_key) is not bytes:
            raise DeliveryError("invalid pin")
        X25519PublicKey.from_public_bytes(public_key)
        if identity in self._pins and self._pins[identity] != public_key:
            raise DeliveryError("pin replacement requires a new trusted registry")
        self._pins[identity] = public_key

    def seal(self, context: Context, values: tuple[int, ...]) -> Envelope:
        if context.sender != self.identity or context.recipient not in self._pins:
            raise DeliveryError("unknown recipient or sender mismatch")
        encoded = context.encode()
        payload = encode_field(values, context)
        try:
            recipient = X25519PublicKey.from_public_bytes(self._pins[context.recipient])
            enc, shared = _auth_encap(self._private, recipient, X25519PrivateKey.generate())
            key, nonce, _ = _key_schedule(shared, encoded)
            ciphertext = AESGCM(key).encrypt(nonce, payload, encoded)
        except (ValueError, TypeError) as exc:
            raise DeliveryError("authenticated delivery failed") from exc
        return Envelope(encoded, enc, ciphertext)

    def open(self, expected: Context, packet: Envelope) -> tuple[int, ...]:
        # Atomic replay check/decrypt/commit. Failed opens do not reserve a slot.
        with self._receive_lock:
            return self._open_locked(expected, packet)

    def _open_locked(self, expected: Context, packet: Envelope) -> tuple[int, ...]:
        encoded = expected.encode()
        if (expected.recipient != self.identity or expected.sender not in self._pins
                or packet.suite != SUITE or packet.context != encoded
                or type(packet.enc) is not bytes or len(packet.enc) != 32
                or type(packet.ciphertext) is not bytes
                or len(packet.ciphertext) != math.prod(expected.shape)
                    * ((expected.prime.bit_length() + 7) // 8) + 16):
            raise DeliveryError("authenticated delivery failed")
        context_key = hashlib.sha256(encoded).digest()
        if context_key in self._received_contexts:
            raise DeliveryError("duplicate delivery context")
        try:
            sender = X25519PublicKey.from_public_bytes(self._pins[expected.sender])
            shared = _auth_decap(self._private, sender, packet.enc)
            key, nonce, _ = _key_schedule(shared, encoded)
            data = AESGCM(key).decrypt(nonce, packet.ciphertext, encoded)
            values = decode_field(data, expected)
        except Exception as exc:
            # Network-facing callers must expose only a generic failure.
            raise DeliveryError("authenticated delivery failed") from exc
        self._received_contexts.add(context_key)
        return values
