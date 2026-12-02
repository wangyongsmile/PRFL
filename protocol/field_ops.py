"""Finite-field operations, Shamir reconstruction and public session types."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Iterable
import hashlib
import json

Vector = tuple[int, ...]
KNOWN_PRIMES = {2147483647, 2**61 - 1, 2**127 - 1}
DEFAULT_PRIME = 2**127 - 1



class ProtocolError(ValueError):
    pass


class ThresholdAbort(ProtocolError):
    pass


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _integer(value: int, label: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ProtocolError(f"{label} must be a Python integer")


def _field_vector(values: Vector, length: int, p: int, label: str) -> None:
    if len(values) != length:
        raise ProtocolError(f"{label} has the wrong dimension")
    for value in values:
        _integer(value, label)
        if not 0 <= value < p:
            raise ProtocolError(f"{label} must contain canonical field residues")


def _bounded_vector(values: Vector, length: int, bound: int, label: str) -> None:
    if len(values) != length:
        raise ProtocolError(f"{label} has the wrong dimension")
    for value in values:
        _integer(value, label)
        if abs(value) > bound:
            raise ProtocolError(f"{label} exceeds the declared integer bound")


def center_lift(value: int, p: int) -> int:
    residue = value % p
    return residue if residue <= p // 2 else residue - p


def vector_sum(vectors: Iterable[Vector], length: int, p: int) -> Vector:
    result = [0] * length
    for vector in vectors:
        if len(vector) != length:
            raise ProtocolError("vector-sum dimension mismatch")
        result = [(a + b) % p for a, b in zip(result, vector)]
    return tuple(result)


def dot(left: Vector, right: Vector, p: int) -> int:
    if len(left) != len(right):
        raise ProtocolError("dot-product dimension mismatch")
    return sum(a * b for a, b in zip(left, right)) % p


def shamir_reconstruct(shares: dict[int, Vector], threshold: int, p: int) -> Vector:
    if len(shares) < threshold:
        raise ThresholdAbort("fewer than the required distinct Shamir responses")
    points = sorted(shares)[:threshold]
    if any(not 0 < x < p for x in points):
        raise ProtocolError("invalid Shamir response abscissa")
    length = len(shares[points[0]])
    for x in points:
        _field_vector(shares[x], length, p, "Shamir response")
    result = [0] * length
    for x in points:
        numerator, denominator = 1, 1
        for other in points:
            if x != other:
                numerator = numerator * (-other) % p
                denominator = denominator * (x - other) % p
        coefficient = numerator * pow(denominator, -1, p) % p
        result = [(a + coefficient * b) % p for a, b in zip(result, shares[x])]
    return tuple(result)


@dataclass(frozen=True)
class Parameters:
    n: int
    d: int
    bound: int
    alpha_max: int
    threshold: int
    dealers: int = 3
    scale: int = 1
    p: int = DEFAULT_PRIME
    extra_columns: int = 2

    def __post_init__(self):
        for name in ("n", "d", "bound", "alpha_max", "threshold", "dealers", "scale", "p", "extra_columns"):
            _integer(getattr(self, name), name)
        if min(self.n, self.d, self.bound, self.alpha_max, self.threshold, self.dealers, self.scale, self.extra_columns) < 1:
            raise ProtocolError("profile parameters must be positive")
        if self.p not in KNOWN_PRIMES:
            raise ProtocolError("prototype restricts p to an explicit known-prime allowlist")
        if max(self.n, self.dealers) >= self.p or self.threshold > self.n:
            raise ProtocolError("invalid participant count or reconstruction threshold")
        # beta=1. Worst-case pairwise squared-distance difference is 4*d*B^2.
        if self.p <= 8 * self.alpha_max * self.d * self.bound**2:
            raise ProtocolError("p must exceed 8*alpha_max*d*B^2 for centered score differences")
        # Stronger all-k form of p > 2*k*B.
        if self.p <= 2 * self.n * self.bound:
            raise ProtocolError("p must exceed 2*n*B so every permitted selected sum decodes")

    @property
    def q(self) -> int:
        return 2 * self.d + 2

    @property
    def m(self) -> int:
        return self.d + self.extra_columns

    @property
    def client_ids(self) -> tuple[int, ...]:
        return tuple(range(1, self.n + 1))

    @property
    def encoding_id(self) -> str:
        return _digest(["matrix-repair-v2", asdict(self), {"beta": 1, "mu": 0, "s_last": 1}])


def _hash_string(value: str, label: str) -> None:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ProtocolError(f"{label} must be a canonical lowercase SHA256 digest")


@dataclass(frozen=True)
class BatchDescriptor:
    """Offline commitment: no round, model hash, or online instance is needed."""
    client_id: int
    encoding_id: str
    qualified_dealers: tuple[int, ...]
    family_id: str
    nonce: str
    batch_id: str

    @classmethod
    def create(cls, client_id, encoding_id, qualified_dealers, family_id, nonce):
        values = (client_id, encoding_id, qualified_dealers, family_id, nonce)
        return cls(*values, _digest(["offline-batch-v2", *values]))

    def is_canonical(self):
        return self == self.create(self.client_id, self.encoding_id, self.qualified_dealers, self.family_id, self.nonce)


@dataclass(frozen=True)
class SessionBinding:
    """Authenticated context in this ideal local model; hashing is not authentication."""
    round_id: str
    model_hash: str
    encoding_id: str
    qualified_dealers: tuple[int, ...]
    family_id: str
    final_cohort: tuple[int, ...]
    batch_ids: tuple[tuple[int, str], ...]
    sid: str

    @classmethod
    def create(cls, round_id, model_hash, encoding_id, qualified_dealers,
               family_id, final_cohort, batch_ids):
        if not isinstance(round_id, str) or not round_id:
            raise ProtocolError("a nonempty round identifier is required")
        for value, label in ((model_hash, "model hash"), (encoding_id, "encoding ID"), (family_id, "family ID")):
            _hash_string(value, label)
        for ids, label in ((qualified_dealers, "qualified dealers"), (final_cohort, "final cohort")):
            if not isinstance(ids, tuple) or not ids or ids != tuple(sorted(set(ids))) or any(type(i) is not int or i <= 0 for i in ids):
                raise ProtocolError(f"{label} must be sorted distinct positive integer IDs")
        if not isinstance(batch_ids, tuple) or tuple(i for i, _ in batch_ids) != final_cohort:
            raise ProtocolError("batch manifest must exactly cover the final cohort in order")
        if len({batch for _, batch in batch_ids}) != len(batch_ids):
            raise ProtocolError("batch manifest contains duplicate batches")
        for _, batch in batch_ids:
            _hash_string(batch, "batch ID")
        values = (round_id, model_hash, encoding_id, qualified_dealers, family_id, final_cohort, batch_ids)
        return cls(*values, _digest(["online-session-v2", *values]))

    def is_canonical(self):
        return self == self.create(self.round_id, self.model_hash, self.encoding_id,
                                   self.qualified_dealers, self.family_id, self.final_cohort, self.batch_ids)


@dataclass(frozen=True)
class SelectionRequest:
    sid: str
    selected_ids: tuple[int, ...]
    binding: str

    @classmethod
    def create(cls, sid: str, selected_ids: tuple[int, ...]):
        canonical = tuple(sorted(selected_ids))
        if len(set(canonical)) != len(canonical):
            raise ProtocolError("selection contains duplicate client IDs")
        return cls(sid, canonical, _digest([sid, canonical]))

    def is_canonical(self) -> bool:
        return self == self.create(self.sid, self.selected_ids)


@dataclass(frozen=True)
class AggregateResult:
    sid: str
    base_model_hash: str
    selected_ids: tuple[int, ...]
    integer_sum: tuple[int, ...]
    decoded_mean: tuple[Fraction, ...]
    responders: tuple[int, ...]


@dataclass(frozen=True)
class AbortRecord:
    sid: str
    retained_model_hash: str
    consumed_batch_ids: tuple[str, ...]
    missing_uploads: tuple[int, ...]
    reason: str
    update_released: bool = False
