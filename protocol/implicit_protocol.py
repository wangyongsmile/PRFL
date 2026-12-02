"""Single-process research implementation of the implicit whole-matrix repair.

Passive Shamir/BGW with independent resharing, authenticated HPKE transport,
one-use session binding, and original AS-relayed encrypted-share route. No network,
process isolation, malicious-party/VSS security, deployment claim or ML training.
All production-facing randomness uses secrets.SystemRandom (no seed argument).
AuditTrace is an omniscient TEST object passed through instrumented test calls.
Actual separated role calls MUST use trace=None; security arguments concern the
role-message projection after removing this omniscient instrumentation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import secrets
import sqlite3
import threading

from field_ops import (Parameters, ProtocolError, ThresholdAbort, BatchDescriptor,
                           SessionBinding, SelectionRequest, AbortRecord, AggregateResult,
                           center_lift, dot, vector_sum, shamir_reconstruct,
                           _field_vector, _bounded_vector)
from private_delivery import Context, Endpoint, Envelope, MAX_ELEMENTS, DeliveryError

Vector = tuple[int, ...]


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def vector_digest(value: Vector) -> str:
    return hashlib.sha256(b"".join(v.to_bytes(16, "big") for v in value)).hexdigest()


@dataclass(frozen=True)
class ImplicitParameters(Parameters):
    dealer_threshold: int = 2
    max_attempts: int = 20

    def __post_init__(self):
        super().__post_init__()
        if self.threshold < 2:
            raise ProtocolError("implicit client-collusion profile requires tau_C >= 2")
        if type(self.dealer_threshold) is not int or not 2 <= self.dealer_threshold <= self.dealers:
            raise ProtocolError("DKC threshold must be an integer >=2")
        if self.dealers < 2 * self.dealer_threshold - 1:
            raise ProtocolError("passive BGW needs K >= 2*tau_K-1")
        if self.extra_columns != 2 or 2 * self.q + self.m > MAX_ELEMENTS:
            raise ProtocolError("implicit profile uses exactly two extra columns and <=1e6 elements/frame")
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 20:
            raise ProtocolError("candidate attempt limit must be 1..20")

    @property
    def encoding_id(self):
        return digest(["implicit-whole-matrix-as-relay-v2", asdict(self),
                       {"beta": 1, "mu": 0, "s_last": 1, "E": "[I,R]", "D": "[I;0]"}])


@dataclass
class AuditTrace:
    """In-memory protocol-level role views; exports contain only hashes/counts.

    Records input randomness, independent polynomial coefficients, reconstructed
    outputs and plaintext sends/receives. Endpoint static keys remain in the
    endpoint objects. Internal HPKE ephemeral random tapes are not exported by
    private_delivery; its ciphertexts and authentication API are recorded.
    This test harness can inspect all roles; deployed roles must be isolated.
    """
    private: dict[str, list[dict]] = field(default_factory=dict, repr=False)
    endpoints: dict[str, Endpoint] = field(default_factory=dict, repr=False)
    packets: list[Envelope] = field(default_factory=list, repr=False)
    phases: dict[str, int] = field(default_factory=dict)
    public_accepts: list[dict] = field(default_factory=list)
    capture_private: bool = False
    packet_count: int = 0
    wire_bytes: int = 0
    opaque_relay_views: dict[str, list[Envelope]] = field(default_factory=dict, repr=False)

    def record(self, role, phase, label, values):
        if self.capture_private:
            self.private.setdefault(role, []).append({"phase": phase, "label": label,
                                                      "values": tuple(values)})

    def packet(self, phase, packet):
        if self.capture_private:
            self.packets.append(packet)
        self.packet_count += 1
        self.wire_bytes += len(packet.wire_bytes())
        self.phases[phase] = self.phases.get(phase, 0) + 1

    def summary(self):
        return {"role_event_counts": {role: len(events) for role, events in self.private.items()},
                "role_event_hashes": {role: digest(events) for role, events in self.private.items()},
                "packet_count": self.packet_count,
                "wire_bytes": self.wire_bytes,
                "phases": dict(self.phases), "candidate_statuses": list(self.public_accepts),
                "opaque_relay_view_counts": {role: len(items) for role, items in self.opaque_relay_views.items()},
                "private_values_exported": False,
                "scope": "Protocol plaintext views in memory; no raw secret/key export or HPKE ephemeral random tape capture"}

    def observe_opaque(self, role, packets):
        if self.capture_private:
            self.opaque_relay_views.setdefault(role, []).extend(packet.envelope for packet in packets)


class MemoryLedger:
    """Fail-closed within one process only; use SQLiteLedger for restart protection."""
    def __init__(self):
        self._keys = set()
        self._lock = threading.Lock()

    def reserve(self, role, entries):
        keys = [(role, kind, value) for kind, value in entries]
        with self._lock:
            if len(set(keys)) != len(keys) or any(key in self._keys for key in keys):
                raise ProtocolError("one-use resource already consumed or repeated")
            self._keys.update(keys)


class SQLiteLedger:
    """Transactional consumed-resource ledger, not secret/state persistence.

    Restarted sessions cannot resume: reusing consumed material is rejected.
    A crash after reservation therefore consumes the complete session. Deleting,
    rolling back or replacing this database is outside this local guarantee.
    Each real role needs its own protected durable database/identity registry.
    """
    def __init__(self, path: str | Path):
        self.path = str(path)
        connection = sqlite3.connect(self.path, timeout=10)
        try:
            connection.execute("CREATE TABLE IF NOT EXISTS consumed (role TEXT NOT NULL, kind TEXT NOT NULL, token TEXT NOT NULL, PRIMARY KEY(role,kind,token))")
            connection.commit()
        finally:
            connection.close()

    def reserve(self, role, entries):
        keys = [(role, kind, value) for kind, value in entries]
        if len(set(keys)) != len(keys):
            raise ProtocolError("repeated one-use resource in reservation")
        connection = sqlite3.connect(self.path, timeout=10)
        try:
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("BEGIN IMMEDIATE")
            connection.executemany("INSERT INTO consumed(role,kind,token) VALUES(?,?,?)", keys)
            connection.commit()
        except sqlite3.IntegrityError as exc:
            connection.rollback()
            raise ProtocolError("durable one-use resource already consumed") from exc
        finally:
            connection.close()


def _entries(binding, fingerprints):
    return [("round", binding.round_id), ("family", binding.family_id), ("sid", binding.sid)] + [
        ("batch", batch) for _, batch in binding.batch_ids] + [("mask", value) for value in fingerprints]


def _context(params, phase, batch, owner, sender, recipient, obj, holder, length,
             binding=None, selection="offline", dealer="online"):
    return Context(phase, batch, dealer, owner, sender, recipient, obj, holder, params.p, (length,),
                   sid=binding.sid if binding else "offline",
                   roster=digest(binding.final_cohort) if binding else "offline", selection=selection)


def _send(endpoint, context, values, trace=None):
    packet = endpoint.seal(context, tuple(values))
    if trace is not None:
        trace.record(endpoint.identity, "send:" + context.phase, context.object_id, values)
        trace.packet(context.phase, packet)
    return packet


def _open(endpoint, context, packet, trace=None):
    values = endpoint.open(context, packet)
    if trace is not None:
        trace.record(endpoint.identity, "receive:" + context.phase, context.object_id, values)
    return values


def _random_vector(n, p, rng):
    return tuple(rng.randrange(p) for _ in range(n))


def _share(secret, points, threshold, p, rng, trace=None, role="", label=""):
    shares = {j: [] for j in points}
    coefficients = []
    for value in secret:
        polynomial = (value,) + _random_vector(threshold - 1, p, rng)
        if trace is not None and trace.capture_private:
            coefficients.extend(polynomial)
        for j in points:
            evaluated = 0
            for coefficient in reversed(polynomial):
                evaluated = (evaluated * j + coefficient) % p
            shares[j].append(evaluated)
    if trace is not None:
        trace.record(role, "polynomial-randomness", label, coefficients)
    return {j: tuple(v) for j, v in shares.items()}


def _weights(points, p):
    weights = {}
    for j in points:
        num, den = 1, 1
        for other in points:
            if other != j:
                num, den = num * (-other) % p, den * (j - other) % p
        weights[j] = num * pow(den, -1, p) % p
    return weights


def implicit_matvec(a, r, vector, p):
    factor = dot(r, vector, p)
    return tuple((entry + ai * factor) % p for entry, ai in zip(vector, a))


def implicit_row_inverse(x, a, r, determinant, p):
    factor = dot(x, a, p) * pow(determinant, -1, p) % p
    return tuple((xi - factor * ri) % p for xi, ri in zip(x, r))


def _client_determinant(a, r, p):
    return (1 + dot(r, a, p)) % p


@dataclass(frozen=True)
class ServerMaterial:
    batch: BatchDescriptor
    b: Vector = field(repr=False)
    z: Vector = field(repr=False)


@dataclass(frozen=True)
class ServerSetup:
    parameters: ImplicitParameters
    family_id: str
    qualified_dealers: tuple[int, ...]
    material: dict[int, ServerMaterial] = field(repr=False)
    endpoint: Endpoint = field(repr=False)


@dataclass(frozen=True)
class QueryPacket:
    sid: str
    client_id: int
    batch_id: str
    envelope: Envelope


@dataclass(frozen=True)
class UploadPacket:
    sid: str
    client_id: int
    batch_id: str
    envelope: Envelope
    encrypted_shares: tuple[MaskSharePacket, ...]


@dataclass(frozen=True)
class MaskSharePacket:
    sid: str
    owner: int
    holder: int
    batch_id: str
    envelope: Envelope


@dataclass(frozen=True)
class SelectionPacket:
    request: SelectionRequest
    recipient: int
    envelope: Envelope
    forwarded_shares: tuple[MaskSharePacket, ...]


@dataclass(frozen=True)
class ResponsePacket:
    sid: str
    selection_binding: str
    respondent: int
    envelope: Envelope


@dataclass(frozen=True)
class AbortPacket:
    record: AbortRecord
    recipient: int
    envelope: Envelope


def make_binding(setup, round_id, model_hash):
    return SessionBinding.create(round_id, model_hash, setup.parameters.encoding_id,
                                 setup.qualified_dealers, setup.family_id, setup.parameters.client_ids,
                                 tuple((i, setup.material[i].batch.batch_id) for i in setup.parameters.client_ids))


def share_manifest(packets):
    """Bind the complete ordered list and all wrapper/inner-envelope metadata."""
    h = hashlib.sha256(b"PRFL-AS-RELAY-SHARES-v2")
    for packet in packets:
        h.update(digest([packet.sid, packet.owner, packet.holder, packet.batch_id]).encode())
        wire = packet.envelope.wire_bytes()
        h.update(len(wire).to_bytes(8, "big"))
        h.update(wire)
    return h.hexdigest()


def check_share_wrapper(params, binding, all_batches, packet, owner, holder):
    """Public metadata check only; AS must never open the inner ciphertext."""
    if (packet.sid != binding.sid or packet.owner != owner or packet.holder != holder
            or packet.batch_id != dict(all_batches).get(owner)):
        raise ProtocolError("inner share has wrong sid/owner/holder/batch")
    context = _context(params, "W-share", packet.batch_id, f"C{owner}", f"C{owner}", f"C{holder}",
                       "projected-W-share", holder, params.d, binding)
    envelope = packet.envelope
    if (envelope.context != context.encode() or envelope.suite != (32, 1, 1)
            or type(envelope.enc) is not bytes or len(envelope.enc) != 32
            or type(envelope.ciphertext) is not bytes
            or len(envelope.ciphertext) != params.d*((params.p.bit_length()+7)//8)+16):
        raise ProtocolError("inner share has invalid authenticated layout")
    return context


@dataclass
class Client:
    params: ImplicitParameters
    client_id: int
    batch: BatchDescriptor
    all_batches: tuple[tuple[int, str], ...]
    endpoint: Endpoint = field(repr=False)
    _alpha: int = field(repr=False)
    _embedding_r: Vector = field(repr=False)
    _embedding_s: Vector = field(repr=False)
    _a: Vector = field(repr=False)
    _rank_r: Vector = field(repr=False)
    _det: int = field(repr=False)
    _T: Vector = field(repr=False)
    _binding: SessionBinding | None = None
    _status: str = "OFFLINE"
    _R0: Vector = field(default=(), repr=False)
    _R1: Vector = field(default=(), repr=False)
    _V: Vector = field(default=(), repr=False)
    _selected: SelectionRequest | None = None
    _selection_packet_hash: str | None = None
    _response: ResponsePacket | None = field(default=None, repr=False)

    def bind_session(self, binding, expected_round_id, expected_model_hash, ledger, trace=None):
        if (not binding.is_canonical() or (binding.round_id, binding.model_hash) != (expected_round_id, expected_model_hash)
                or binding.encoding_id != self.params.encoding_id or binding.final_cohort != self.params.client_ids
                or binding.qualified_dealers != self.batch.qualified_dealers or binding.family_id != self.batch.family_id
                or binding.batch_ids != self.all_batches or not self.batch.is_canonical()
                or self.batch.client_id != self.client_id
                or dict(binding.batch_ids).get(self.client_id) != self.batch.batch_id):
            raise ProtocolError("client session, expected model/round, full roster or batch binding mismatch")
        if self._binding is not None:
            if self._binding == binding and self._status == "BOUND":
                return
            raise ProtocolError("client material already bound/consumed")
        if self._status != "OFFLINE":
            raise ProtocolError("client offline batch is unavailable")
        ledger.reserve(self.endpoint.identity, _entries(binding, [vector_digest(self._a), vector_digest(self._rank_r), vector_digest(self._T)]))
        self._binding, self._status = binding, "BOUND"
        rng = secrets.SystemRandom()
        self._R0, self._R1 = _random_vector(self.params.d, self.params.p, rng), _random_vector(self.params.d, self.params.p, rng)
        self._V = _random_vector(self.params.m, self.params.p, rng)
        if trace is not None:
            for label, value in (("R0", self._R0), ("R1", self._R1), ("V", self._V)):
                trace.record(self.endpoint.identity, "online-independent-local-randomness", label, value)

    def _make_encrypted_mask_shares(self, trace=None):
        if self._status != "BOUND":
            raise ProtocolError("W sharing requires unused bound client")
        p = self.params
        shares = _share(self._V[:p.d], p.client_ids, p.threshold, p.p, secrets.SystemRandom(),
                        trace, self.endpoint.identity, "fresh-online-W")
        packets = []
        for holder in p.client_ids:
            context = _context(p, "W-share", self.batch.batch_id, f"C{self.client_id}", self.endpoint.identity,
                               f"C{holder}", "projected-W-share", holder, p.d, self._binding)
            packets.append(MaskSharePacket(self._binding.sid, self.client_id, holder, self.batch.batch_id,
                                           _send(self.endpoint, context, shares[holder], trace)))
        return tuple(packets)

    def answer_query(self, packet, update, trace=None):
        p = self.params
        if self._status != "BOUND":
            raise ProtocolError("combined upload requires unused bound material")
        if (packet.sid, packet.client_id, packet.batch_id) != (self._binding.sid, self.client_id, self.batch.batch_id):
            raise ProtocolError("wrong query session/client/batch")
        _bounded_vector(update, p.d, p.bound, "quantized update")
        context = _context(p, "query", self.batch.batch_id, f"C{self.client_id}", "AS", self.endpoint.identity,
                           "e", self.client_id, p.q, self._binding)
        e = _open(self.endpoint, context, packet.envelope, trace)
        x = []
        for j, value in enumerate(update):
            x.extend(((self._embedding_r[j] - 2 * self._alpha * value) % p.p, self._embedding_s[j]))
        x.extend(((self._embedding_r[-1] + self._alpha * sum(v*v for v in update)) % p.p, 1))
        c1 = implicit_row_inverse(tuple(x), self._a, self._rank_r, self._det, p.p)
        encoded = tuple(v % p.p for v in update) + (dot(update, self._R0, p.p), dot(update, self._R1, p.p))
        c2 = vector_sum((encoded, self._V), p.m, p.p)
        u = vector_sum((implicit_matvec(self._a, self._rank_r, e, p.p), self._T), p.q, p.p)
        encrypted_shares = self._make_encrypted_mask_shares(trace)
        context = _context(p, "combined-upload", self.batch.batch_id, f"C{self.client_id}", self.endpoint.identity,
                           "AS", "c1-c2-u:" + share_manifest(encrypted_shares), self.client_id, 2 * p.q + p.m, self._binding)
        upload = UploadPacket(self._binding.sid, self.client_id, self.batch.batch_id,
                              _send(self.endpoint, context, c1 + c2 + u, trace), encrypted_shares)
        self._status = "UPLOADED"
        self._drop_material()
        return upload

    def _drop_material(self):
        self._a = self._rank_r = self._T = self._embedding_r = self._embedding_s = ()
        self._R0 = self._R1 = self._V = ()
        self._det, self._alpha = 0, 0  # Reference deletion is not secure erasure.

    def answer_selection(self, packet, trace=None):
        request, p = packet.request, self.params
        if self._status not in ("UPLOADED", "RESPONDED") or self._binding is None:
            raise ProtocolError("selection requires active completed upload")
        if (not request.is_canonical() or request.sid != self._binding.sid or packet.recipient != self.client_id
                or self.client_id not in request.selected_ids or not set(request.selected_ids) <= set(p.client_ids)
                or len(request.selected_ids) < p.threshold):
            raise ProtocolError("wrong selection session, canonical set or selected responder")
        if self._selected is not None:
            if request != self._selected:
                raise ProtocolError("second selected set is forbidden, including after response")
            if digest([hashlib.sha256(packet.envelope.wire_bytes()).hexdigest(), share_manifest(packet.forwarded_shares)]) != self._selection_packet_hash:
                raise ProtocolError("changed envelope is not an idempotent selection retry")
            return self._response  # Exact same cached envelope; no fresh release.
        if type(packet.forwarded_shares) is not tuple or tuple(item.owner for item in packet.forwarded_shares) != request.selected_ids:
            raise ProtocolError("forwarded owner set must exactly equal fixed S in canonical order")
        inner_contexts = [check_share_wrapper(p, self._binding, self.all_batches, item, owner, self.client_id)
                          for owner, item in zip(request.selected_ids, packet.forwarded_shares)]
        context = _context(p, "selection", self.batch.batch_id, "cohort", "AS", self.endpoint.identity,
                           "fixed-S:" + share_manifest(packet.forwarded_shares), self.client_id, len(request.selected_ids), self._binding, request.binding)
        values = _open(self.endpoint, context, packet.envelope, trace)
        if values != request.selected_ids:
            raise ProtocolError("authenticated selection payload differs from descriptor")
        self._selected = request
        self._selection_packet_hash = digest([hashlib.sha256(packet.envelope.wire_bytes()).hexdigest(), share_manifest(packet.forwarded_shares)])
        # Lock S before opening inner ciphertexts. A malicious/inconsistent
        # authenticated forward that fails here consumes the responder state.
        self._status = "FORWARD_FAILED"
        if trace is not None:
            trace.observe_opaque(self.endpoint.identity, packet.forwarded_shares)
        received = [_open(self.endpoint, inner_context, item.envelope, trace)
                    for inner_context, item in zip(inner_contexts, packet.forwarded_shares)]
        value = vector_sum(received, p.d, p.p)
        response_context = _context(p, "aggregate-response", self.batch.batch_id, "selected-cohort", self.endpoint.identity,
                                    "AS", "sum-selected-W-shares", self.client_id, p.d, self._binding, request.binding)
        self._response = ResponsePacket(self._binding.sid, request.binding, self.client_id,
                                        _send(self.endpoint, response_context, value, trace))
        self._status = "RESPONDED"
        return self._response

    def accept_abort(self, packet, trace=None):
        record = packet.record
        if (self._binding is None or packet.recipient != self.client_id or record.sid != self._binding.sid
                or record.retained_model_hash != self._binding.model_hash or type(record.update_released) is not bool
                or record.consumed_batch_ids != tuple(batch for _, batch in self.all_batches)):
            raise ProtocolError("abort is not bound to this consumed batch/session")
        context = _context(self.params, "abort", self.batch.batch_id, "cohort", "AS", self.endpoint.identity,
                           digest(asdict(record)), self.client_id, 1, self._binding)
        if _open(self.endpoint, context, packet.envelope, trace) != (0,):
            raise ProtocolError("invalid authenticated abort value")
        self._status = "ABORTED"
        self._drop_material()
        self._response = None


class AggregationServer:
    """Receives only its own endpoint, b/z and authenticated online packets.

    Does not retain clients, DKC endpoints, implicit factors or AuditTrace.
    Optional trace arguments are explicit omniscient TEST hooks: the validator
    passes a full trace in its call stack, although it is not saved on this
    object. Actual separated role calls must use trace=None. Lack of an instance
    attribute is not process isolation or a full-view noninterference proof.
    """
    def __init__(self, setup, binding, ledger):
        if not binding.is_canonical() or binding != make_binding(setup, binding.round_id, binding.model_hash):
            raise ProtocolError("server binding mismatch")
        if (setup.endpoint.identity != "AS" or set(setup.material) != set(setup.parameters.client_ids)
                or setup.qualified_dealers != tuple(range(1, setup.parameters.dealers + 1))):
            raise ProtocolError("invalid AS setup roster/identity")
        fingerprints = []
        for i, material in setup.material.items():
            if (not material.batch.is_canonical() or material.batch.client_id != i
                    or material.batch.family_id != setup.family_id
                    or material.batch.qualified_dealers != setup.qualified_dealers
                    or material.batch.encoding_id != setup.parameters.encoding_id):
                raise ProtocolError("server material descriptor mismatch")
            for value in (material.b, material.z):
                _field_vector(value, setup.parameters.q, setup.parameters.p, "AS one-use query pad")
                fingerprints.append(vector_digest(value))
        ledger.reserve("AS", _entries(binding, fingerprints))
        self.setup, self.binding = setup, binding
        self.status, self.query_issued = "OPEN", False
        self.uploads, self.scores, self.responses = {}, {}, {}
        self.encrypted_shares = {}
        self.selection, self.result, self.abort_record = None, None, None
        self._selection_packets = None

    def _active(self):
        if self.status != "OPEN":
            raise ProtocolError("session is consumed: " + self.status)

    def issue_queries(self, guide, perturbation, trace=None):
        self._active()
        p = self.setup.parameters
        if self.query_issued:
            raise ProtocolError("one query per offline batch")
        _bounded_vector(guide, p.d, p.bound, "guide")
        _field_vector(perturbation, p.d, p.p, "perturbation")
        y = tuple(v % p.p for pair in zip(guide, perturbation) for v in pair) + (1, 0)
        packets = {}
        for i, material in self.setup.material.items():
            e = tuple((yi - bi) % p.p for yi, bi in zip(y, material.b))
            context = _context(p, "query", material.batch.batch_id, f"C{i}", "AS", f"C{i}", "e", i, p.q, self.binding)
            packets[i] = QueryPacket(self.binding.sid, i, material.batch.batch_id,
                                      _send(self.setup.endpoint, context, e, trace))
        if trace is not None:
            trace.record("AS", "own-input", "guide", tuple(v % p.p for v in guide))
            trace.record("AS", "own-input", "perturbation", perturbation)
        self.query_issued = True
        return packets

    def accept_upload(self, packet, trace=None):
        self._active()
        p = self.setup.parameters
        if (not self.query_issued or self.selection is not None or packet.sid != self.binding.sid
                or packet.client_id not in p.client_ids or packet.client_id in self.uploads
                or packet.batch_id != self.setup.material[packet.client_id].batch.batch_id):
            raise ProtocolError("wrong, premature or duplicate combined upload")
        i = packet.client_id
        if type(packet.encrypted_shares) is not tuple or tuple(item.holder for item in packet.encrypted_shares) != p.client_ids:
            raise ProtocolError("upload must carry one encrypted share for every fixed-cohort holder")
        for holder, item in zip(p.client_ids, packet.encrypted_shares):
            check_share_wrapper(p, self.binding, self.binding.batch_ids, item, i, holder)
        context = _context(p, "combined-upload", packet.batch_id, f"C{i}", f"C{i}", "AS", "c1-c2-u:" + share_manifest(packet.encrypted_shares), i,
                           2 * p.q + p.m, self.binding)
        values = _open(self.setup.endpoint, context, packet.envelope, trace)
        c1, c2, u = values[:p.q], values[p.q:p.q + p.m], values[p.q + p.m:]
        v = vector_sum((u, self.setup.material[i].z), p.q, p.p)
        score = dot(c1, v, p.p)
        self.uploads[i], self.scores[i] = c2, score
        self.encrypted_shares[i] = packet.encrypted_shares
        if trace is not None:
            trace.observe_opaque("AS", packet.encrypted_shares)
            trace.record("AS", "derived", f"v:{i}", v)
            trace.record("AS", "derived", f"score:{i}", (score,))
        return score

    def select(self, k, trace=None):
        self._active()
        p = self.setup.parameters
        if type(k) is not int or not p.threshold <= k <= p.n:
            raise ProtocolError("selection requires tau_C <= k <= fixed cohort size")
        if self.selection is not None:
            if len(self.selection.selected_ids) == k:
                return self._selection_packets
            raise ProtocolError("selected-set switch forbidden")
        if set(self.uploads) != set(p.client_ids):
            raise ProtocolError("selection requires every fixed-cohort combined upload with its complete encrypted-share bundle")
        anchor = min(p.client_ids)
        order = sorted(p.client_ids, key=lambda i: (center_lift(self.scores[i] - self.scores[anchor], p.p), i))
        self.selection = SelectionRequest.create(self.binding.sid, tuple(order[:k]))
        packets = {}
        for i in self.selection.selected_ids:
            forwarded = tuple(self.encrypted_shares[owner][i-1] for owner in self.selection.selected_ids)
            context = _context(p, "selection", self.setup.material[i].batch.batch_id, "cohort", "AS", f"C{i}",
                               "fixed-S:" + share_manifest(forwarded), i, k, self.binding, self.selection.binding)
            packets[i] = SelectionPacket(self.selection, i, _send(self.setup.endpoint, context, self.selection.selected_ids, trace), forwarded)
        self._selection_packets = packets
        return packets

    def accept_response(self, packet, trace=None):
        self._active()
        if (self.selection is None or packet.sid != self.binding.sid
                or packet.selection_binding != self.selection.binding
                or packet.respondent not in self.selection.selected_ids or packet.respondent in self.responses):
            raise ProtocolError("wrong or duplicate selected-set aggregate response")
        p, i = self.setup.parameters, packet.respondent
        context = _context(p, "aggregate-response", self.setup.material[i].batch.batch_id, "selected-cohort", f"C{i}", "AS",
                           "sum-selected-W-shares", i, p.d, self.binding, self.selection.binding)
        self.responses[i] = _open(self.setup.endpoint, context, packet.envelope, trace)

    def _abort(self, reason):
        self._active()
        self.status = "ABORTED"
        self.abort_record = AbortRecord(self.binding.sid, self.binding.model_hash,
                                       tuple(batch for _, batch in self.binding.batch_ids),
                                       tuple(i for i in self.binding.final_cohort if i not in self.uploads), reason,
                                       update_released=len(self.responses) >= self.setup.parameters.threshold)
        # Once tau distinct aggregate shares have arrived, AS can already infer
        # the selected sum. An application abort cannot undo that disclosure.

    def abort_incomplete_uploads(self):
        if len(self.uploads) == self.setup.parameters.n:
            raise ProtocolError("no upload is missing")
        self._abort("fixed-cohort encrypted-share combined-upload deadline failed; discard complete session")
        return self.abort_record

    def abort_packets(self, trace=None):
        if self.status != "ABORTED":
            raise ProtocolError("session has not aborted")
        packets, p = {}, self.setup.parameters
        for i in p.client_ids:
            context = _context(p, "abort", self.setup.material[i].batch.batch_id, "cohort", "AS", f"C{i}",
                               digest(asdict(self.abort_record)), i, 1, self.binding)
            packets[i] = AbortPacket(self.abort_record, i, _send(self.setup.endpoint, context, (0,), trace))
        return packets

    def finalize(self, trace=None):
        self._active()
        p = self.setup.parameters
        if self.selection is None:
            raise ProtocolError("selection missing")
        if len(self.responses) < p.threshold:
            self._abort("selected responses below threshold; no output, no change of selected set")
            raise ThresholdAbort("threshold reconstruction failed; all assigned batches remain consumed")
        selected_w = shamir_reconstruct(self.responses, p.threshold, p.p)
        total = vector_sum((self.uploads[i] for i in self.selection.selected_ids), p.m, p.p)
        integer_sum = tuple(center_lift(ci - wi, p.p) for ci, wi in zip(total[:p.d], selected_w))
        if any(abs(value) > len(self.selection.selected_ids) * p.bound for value in integer_sum):
            self._abort("decoded sum exceeds declared bound")
            raise ProtocolError("invalid decoded sum")
        self.result = AggregateResult(self.binding.sid, self.binding.model_hash, self.selection.selected_ids,
                                      integer_sum, tuple(Fraction(v, len(self.selection.selected_ids) * p.scale) for v in integer_sum),
                                      tuple(sorted(self.responses)))
        self.status = "COMPLETE"
        if trace is not None:
            trace.record("AS", "allowed-aggregate-output", "sum-selected-W", selected_w)
            trace.record("AS", "allowed-aggregate-output", "integer-sum", tuple(v % p.p for v in integer_sum))
        return self.result


@dataclass(frozen=True)
class Prepared:
    clients: dict[int, Client]
    server_setup: ServerSetup
    audit: AuditTrace = field(repr=False)


def prepare_offline(params: ImplicitParameters, *, max_work_elements: int = 5_000_000,
                    capture_audit: bool = False) -> Prepared:
    """Joint passive DKC, full vectors, no q*q allocation and no online model input.

    Work budget counts a conservative linear communication-field estimate for
    one attempt; rejection retries are limited separately. Real-vector runs are
    intentionally not triggered by this module or its small validator.
    """
    if not isinstance(params, ImplicitParameters):
        raise ProtocolError("implicit protocol parameters required")
    if type(capture_audit) is not bool:
        raise ProtocolError("capture_audit must be a Boolean; default False avoids secret capture")
    estimate = (params.q * params.dealers**2 + params.n * params.q * params.dealer_threshold
                + params.n * ((5 * params.q + 1) * params.dealers**2
                              + 5 * params.q * params.dealer_threshold + params.dealers + 1))
    if type(max_work_elements) is not int or not 1 <= max_work_elements or estimate > max_work_elements:
        raise ProtocolError("offline fixture exceeds explicit field-work budget")
    p, rng = params.p, secrets.SystemRandom()
    points, tau = tuple(range(1, params.dealers + 1)), params.dealer_threshold
    family = secrets.token_hex(32)
    endpoints = {name: Endpoint.generate(name) for name in ["AS"] + [f"C{i}" for i in params.client_ids] + [f"D{j}" for j in points]}
    for endpoint in endpoints.values():
        for name, peer in endpoints.items():
            endpoint.pin(name, peer.public_key)
    audit = AuditTrace(endpoints=endpoints if capture_audit else {}, capture_private=capture_audit)

    def deliver(phase, batch, owner, sender, recipient, obj, holder, values):
        context = _context(params, phase, batch, owner, sender, recipient, obj, holder, len(values), dealer=sender if sender.startswith("D") else "joint")
        return _open(endpoints[recipient], context, _send(endpoints[sender], context, values, audit), audit)

    def jointly_share(batch, owner, shapes):
        inbox = {j: {obj: [] for obj in shapes} for j in points}
        for dealer in points:
            for obj, length in shapes.items():
                contribution = _random_vector(length, p, rng)
                audit.record(f"D{dealer}", "private-independent-contribution", f"{batch}:{obj}", contribution)
                shares = _share(contribution, points, tau, p, rng, audit, f"D{dealer}", f"{batch}:{obj}")
                for holder in points:
                    inbox[holder][obj].append(deliver("DKC-input-share", batch, owner, f"D{dealer}", f"D{holder}", obj, holder, shares[holder]))
        local = {j: {obj: vector_sum(inbox[j][obj], length, p) for obj, length in shapes.items()} for j in points}
        for j in points:
            for obj, value in local[j].items():
                audit.record(f"D{j}", "local-joint-share", f"{batch}:{obj}", value)
        return local

    def output(batch, owner, local, obj, recipient):
        received = {j: deliver("DKC-output-share", batch, owner, f"D{j}", recipient, obj, j, local[j][obj]) for j in points[:tau]}
        value = shamir_reconstruct(received, tau, p)
        audit.record(recipient, "reconstructed-private-output", f"{batch}:{obj}", value)
        return value

    weights = _weights(points, p)

    def reduce_product(batch, owner, label, evaluated):
        length = len(evaluated[points[0]])
        received = {j: [] for j in points}
        for dealer in points:
            audit.record(f"D{dealer}", "local-degree-2t-product", f"{batch}:{label}", evaluated[dealer])
            reshares = _share(evaluated[dealer], points, tau, p, rng, audit, f"D{dealer}", f"{batch}:reduce:{label}")
            for holder in points:
                item = deliver("BGW-degree-reduction", batch, owner, f"D{dealer}", f"D{holder}", label, holder, reshares[holder])
                received[holder].append(tuple(weights[dealer] * v % p for v in item))
        result = {j: vector_sum(received[j], length, p) for j in points}
        for j in points:
            audit.record(f"D{j}", "reduced-degree-t-share", f"{batch}:{label}", result[j])
        return result

    # Common embedding keys are jointly hidden from AS + fewer than tau_K DKCs.
    common_batch = secrets.token_hex(32)
    common = jointly_share(common_batch, "cohort", {"alpha_seed": 1, "embedding_r": params.d + 1, "embedding_s": params.d})
    common_outputs = {}
    for i in params.client_ids:
        values = {obj: output(common_batch, "cohort", common, obj, f"C{i}") for obj in ("alpha_seed", "embedding_r", "embedding_s")}
        # Exact uniformity on {1..alpha_max} is not claimed/needed; positivity is.
        alpha = 1 + values["alpha_seed"][0] % params.alpha_max
        audit.record(f"C{i}", "derived-private", "positive-alpha", (alpha,))
        common_outputs[i] = (alpha, values["embedding_r"], values["embedding_s"])
    client_material, server_material = {}, {}
    for i in params.client_ids:
        owner = f"C{i}"
        for attempt in range(params.max_attempts):
            attempt_id = secrets.token_hex(32)
            local = jointly_share(attempt_id, owner, {"a": params.q, "r": params.q, "b": params.q, "z": params.q})
            h = reduce_product(attempt_id, owner, "h-rTb", {j: (dot(local[j]["r"], local[j]["b"], p),) for j in points})
            ah = reduce_product(attempt_id, owner, "a-times-h", {j: tuple(ai * h[j][0] % p for ai in local[j]["a"]) for j in points})
            for j in points:
                local[j]["T"] = tuple((bi + product - zi) % p for bi, product, zi in zip(local[j]["b"], ah[j], local[j]["z"]))
                audit.record(f"D{j}", "derived-degree-t-share", f"{attempt_id}:T", local[j]["T"])
            a, rank_r, offset = (output(attempt_id, owner, local, obj, owner) for obj in ("a", "r", "T"))
            b, z = (output(attempt_id, owner, local, obj, "AS") for obj in ("b", "z"))
            determinant = _client_determinant(a, rank_r, p)
            audit.record(owner, "client-local-only", f"{attempt_id}:determinant", (determinant,))
            accepted = int(determinant != 0)
            for recipient in ("AS",) + tuple(f"D{j}" for j in points):
                delivered = deliver("candidate-status", attempt_id, owner, owner, recipient, "accepted-only", i, (accepted,))
                if delivered != (accepted,):
                    raise ProtocolError("authenticated candidate status mismatch")
            audit.public_accepts.append({"owner": i, "attempt": attempt + 1, "accepted": bool(accepted), "batch": attempt_id})
            if not accepted:
                continue  # Discard all a/r/b/z/T sharings; no partial reuse.
            descriptor = BatchDescriptor.create(i, params.encoding_id, points, family, attempt_id)
            client_material[i] = (descriptor, a, rank_r, determinant, offset)
            server_material[i] = ServerMaterial(descriptor, b, z)
            break
        else:
            raise ProtocolError("all independent rank-one candidate attempts rejected")
    all_batches = tuple((i, client_material[i][0].batch_id) for i in params.client_ids)
    clients = {}
    for i in params.client_ids:
        descriptor, a, rank_r, determinant, offset = client_material[i]
        alpha, r_embed, s_embed = common_outputs[i]
        clients[i] = Client(params, i, descriptor, all_batches, endpoints[f"C{i}"], alpha, r_embed, s_embed,
                            a, rank_r, determinant, offset)
    return Prepared(clients, ServerSetup(params, family, points, server_material, endpoints["AS"]), audit)
