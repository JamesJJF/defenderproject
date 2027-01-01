"""Lineage-aware, authenticated covariance-intersection corroboration.

Bounded real-time hardening + efficiency pass (same public API and schemas):
- Canonical domain-separated binary framing for HMAC-SHA-256 (raw 32-byte digests,
  hmac.compare_digest) and single-MTU wire records (to_wire/from_wire/ingest_wire).
  Wire verification checks HMAC on exact received bytes BEFORE struct parsing and
  enforces canonical field lengths, strict integer types, and zero trailing bytes.
- Bounded memory: upstream_sources count and UTF-8 byte lengths capped before set
  construction; per-source replay state is O(unique sources) via lexicographic
  (session_epoch, sequence) monotonicity (epoch rollback rejected), with a bounded
  LRU source table that never silently evicts active sources; stale group-member
  bookkeeping pruned at max_age_s.
- Non-poisoning conflicts: an NIS `conflicting_evidence` rejection leaves accepted
  group representatives and sequence anti-replay state unchanged. `insufficient_groups`
  retains original commit semantics (first group is cached for later peers).
  Every failure is counted by category in `gate.stats` (drop accounting).
- Precomputed information-form CI on symmetric 3x3 6-tuples with analytic scalar
  inverse/determinant/trace-product (no NumPy LAPACK calls inside optimization loops).
  chi2_sf uses exact closed forms for df in {1, 2, 3}; chi2_quantile is LRU-cached.

Preserved invariants:
- Disjoint upstream lineage across independence groups; duplicates never reduce
  variance by repetition; pairwise NIS conflict reported, never averaged away.
- Query-time age expiry; evidence.status never promoted above input constituents;
  output shadow/advisory-only; human-on-the-loop commit unaffected.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import hmac
import json
import math
import struct

import numpy as np


RECORD_SCHEMA = "aegis.corroboration-record.v1"
ESTIMATE_SCHEMA = "aegis.corroborated-estimate.v1"
CONFIG_SCHEMA = "aegis.corroboration-config.v1"

_KINDS = {"raw_measurement", "independent_estimate", "derived_estimate"}
_EVIDENCE = {"design-placeholder", "measured"}
_CLOCKS = {"gnss_utc", "ptp_tai", "px4_hrt", "host_monotonic", "simulation_relative"}
_CLASSES = {"safety_critical", "track_state", "map_delta", "video"}

_KIND_TO_CODE = {"raw_measurement": 0, "independent_estimate": 1, "derived_estimate": 2}
_CODE_TO_KIND = {v: k for k, v in _KIND_TO_CODE.items()}
_EVID_TO_CODE = {"design-placeholder": 0, "measured": 1}
_CODE_TO_EVID = {v: k for k, v in _EVID_TO_CODE.items()}
_CLOCK_TO_CODE = {c: i for i, c in enumerate(sorted(_CLOCKS))}
_CODE_TO_CLOCK = {v: k for k, v in _CLOCK_TO_CODE.items()}

_HMAC_DOMAIN = b"AEGIS.CORROBORATION.RECORD.v1\x00"
_WIRE_MAGIC = b"CRB1"
_ID_SLOT = 64
_MAX_UP_WIRE = 16
# Layout: magic, kind, clock, evid, up_count (4B) | seq Q, epoch I | cap d, recv d |
# pos 3d | sym cov 6d (c00,c01,c02,c11,c12,c22) | sid, group, cal_hash, map_id (4x64s)
_BODY_FIXED = struct.Struct("<4sBBBB Q I 2d 3d 6d 64s 64s 64s 64s")
_MIN_BODY_BYTES = _BODY_FIXED.size
_MAX_BODY_BYTES = _BODY_FIXED.size + _MAX_UP_WIRE * (1 + _ID_SLOT)
MIN_WIRE_BYTES = _MIN_BODY_BYTES + 32
MAX_WIRE_BYTES = _MAX_BODY_BYTES + 32

_LANCZOS = (
    0.99999999999980993, 676.5203681218851, -1259.1392167224028,
    771.32342877765313, -176.61502916214059, 12.507343278686905,
    -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
)


class CorroborationError(ValueError):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


def _log_gamma(z: float) -> float:
    # Lanczos approximation (g=7, n=9), accurate to ~1e-15.
    if z < 0.5:
        return math.log(math.pi / math.sin(math.pi * z)) - _log_gamma(1.0 - z)
    z -= 1.0
    x = _LANCZOS[0]
    for i in range(1, 9):
        x += _LANCZOS[i] / (z + i)
    t = z + 7.5
    return 0.5 * math.log(2.0 * math.pi) + (z + 0.5) * math.log(t) - t + math.log(x)


def chi2_sf(x: float, df: int) -> float:
    """Regularized upper incomplete gamma Q(df/2, x/2): chi-square survival."""
    if not math.isfinite(x) or x <= 0.0 or df < 1:
        return 1.0 if x <= 0.0 else float("nan")
    # Exact closed forms for low degrees of freedom used by 3D position gates.
    if df == 1:
        return float(min(max(math.erfc(math.sqrt(0.5 * x)), 0.0), 1.0))
    if df == 2:
        return float(min(max(math.exp(-0.5 * x), 0.0), 1.0))
    if df == 3:
        # Q(3/2, x/2) = erfc(sqrt(x/2)) + sqrt(2x/pi) * exp(-x/2)
        q = math.erfc(math.sqrt(0.5 * x)) + math.sqrt(2.0 * x / math.pi) * math.exp(-0.5 * x)
        return float(min(max(q, 0.0), 1.0))

    a = 0.5 * df
    xx = 0.5 * x
    gln = _log_gamma(a)
    eps = 1e-14
    tiny = 1e-300
    if xx < a + 1.0:
        ap = a
        term = 1.0 / a
        summ = term
        for _ in range(1000):
            ap += 1.0
            term *= xx / ap
            summ += term
            if abs(term) < abs(summ) * eps:
                break
        p = summ * math.exp(-xx + a * math.log(xx) - gln)
        return float(min(max(1.0 - p, 0.0), 1.0))
    b = xx + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / max(b, tiny)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    q = h * math.exp(-xx + a * math.log(xx) - gln)
    return float(min(max(q, 0.0), 1.0))


@lru_cache(maxsize=128)
def chi2_quantile(prob: float, df: int) -> float:
    if not (0.0 < prob < 1.0) or df < 1:
        raise ValueError("prob must be in (0, 1) and df >= 1")
    lo, hi = 0.0, max(10.0, float(df))
    while chi2_sf(hi, df) > 1.0 - prob and hi < 1e6:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if chi2_sf(mid, df) > 1.0 - prob:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def key_fingerprint(key: bytes) -> str:
    return hashlib.sha256(key).hexdigest()[:16]


def calibration_digest(params: dict) -> str:
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Scalar symmetric 3x3 primitives (6-tuple: a=c00, b=c01, c=c02, d=c11, e=c12, f=c22)
# Zero NumPy allocations/LAPACK wrappers inside optimization loops.
# ---------------------------------------------------------------------------


def _sym3_checked(cov) -> tuple[float, float, float, float, float, float]:
    try:
        r0, r1, r2 = cov
        vals = (float(r0[0]), float(r0[1]), float(r0[2]),
                float(r1[0]), float(r1[1]), float(r1[2]),
                float(r2[0]), float(r2[1]), float(r2[2]))
    except (TypeError, ValueError, IndexError) as exc:
        raise CorroborationError("invalid_covariance", "expected finite 3x3 matrix") from exc
    if not all(math.isfinite(v) for v in vals):
        raise CorroborationError("invalid_covariance", "expected finite 3x3 matrix")
    s = (
        vals[0], 0.5 * (vals[1] + vals[3]), 0.5 * (vals[2] + vals[6]),
        vals[4], 0.5 * (vals[5] + vals[7]), vals[8],
    )
    a, b, _, d, _, _ = s
    if not (a > 0.0 and (a * d - b * b) > 0.0 and _det3s(s) > 0.0):
        raise CorroborationError("invalid_covariance", "matrix must be positive definite")
    return s


def _det3s(s) -> float:
    a, b, c, d, e, f = s
    return a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d)


def _inv3s(s) -> tuple[float, float, float, float, float, float]:
    a, b, c, d, e, f = s
    i0 = d * f - e * e
    i1 = c * e - b * f
    i2 = b * e - c * d
    det = a * i0 + b * i1 + c * i2
    if det <= 0.0 or not math.isfinite(det):
        raise CorroborationError("invalid_covariance", "singular or non-positive-definite covariance")
    return (i0 / det, i1 / det, i2 / det, (a * f - c * c) / det, (b * c - a * e) / det, (a * d - b * b) / det)


def _matvec3s(s, v):
    a, b, c, d, e, f = s
    x, y, z = v
    return (a * x + b * y + c * z, b * x + d * y + e * z, c * x + e * y + f * z)


def _tr_prod3s(a, b) -> float:
    return (a[0] * b[0] + a[3] * b[3] + a[5] * b[5]
            + 2.0 * (a[1] * b[1] + a[2] * b[2] + a[4] * b[4]))


def _validate_covariance(cov: np.ndarray) -> np.ndarray:
    """Backward-compatible validator returning symmetrized 3x3 ndarray."""
    arr = np.asarray(cov, dtype=float)
    if arr.shape != (3, 3):
        raise CorroborationError("invalid_covariance", "expected finite 3x3 matrix")
    s = _sym3_checked(arr.tolist())
    return np.array([[s[0], s[1], s[2]], [s[1], s[3], s[4]], [s[2], s[4], s[5]]], dtype=float)


def _cov6_to_mat6_list(s):
    return [[s[0], s[1], s[2]], [s[1], s[3], s[4]], [s[2], s[4], s[5]]]


# ---------------------------------------------------------------------------
# Canonical binary encoding for EvidenceRecord (single Ethernet MTU-sized)
# ---------------------------------------------------------------------------


def _slot64(text: str, field: str, *, allow_empty: bool = True, max_bytes: int = _ID_SLOT) -> bytes:
    if not isinstance(text, str):
        raise CorroborationError("record_format", f"{field} must be str")
    try:
        b = text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise CorroborationError("record_format", f"{field} invalid utf-8") from exc
    if (not allow_empty and not b) or b"\x00" in b or len(b) > min(max_bytes, _ID_SLOT):
        raise CorroborationError("record_format", f"{field} length/nul violation ({len(b)} bytes)")
    return b.ljust(_ID_SLOT, b"\x00")


def _slot64_decode(slot: bytes, field: str, *, allow_empty: bool = True) -> str:
    idx = slot.find(b"\x00")
    raw = slot if idx < 0 else slot[:idx]
    if slot != raw + b"\x00" * (_ID_SLOT - len(raw)):
        raise CorroborationError("wire_format", f"non-canonical zero padding in {field}")
    if not allow_empty and not raw:
        raise CorroborationError("wire_format", f"empty {field}")
    try:
        return raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise CorroborationError("wire_format", f"{field} invalid utf-8") from exc


def _encode_body(rec: EvidenceRecord, *, max_upstream: int = _MAX_UP_WIRE, max_id_bytes: int = _ID_SLOT) -> bytes:
    if rec.kind not in _KIND_TO_CODE:
        raise CorroborationError("kind", str(rec.kind))
    if rec.clock_domain not in _CLOCK_TO_CODE:
        raise CorroborationError("clock_domain", str(rec.clock_domain))
    if rec.evidence_status not in _EVID_TO_CODE:
        raise CorroborationError("evidence_status", str(rec.evidence_status))
    if isinstance(rec.sequence, bool) or not isinstance(rec.sequence, int) or not (0 <= rec.sequence < (1 << 64)):
        raise CorroborationError("invalid_sequence", "sequence must be uint64 integer")
    if isinstance(rec.session_epoch, bool) or not isinstance(rec.session_epoch, int) or not (0 <= rec.session_epoch < (1 << 32)):
        raise CorroborationError("invalid_epoch", "session_epoch must be uint32 integer")
    cap, rtime = rec.capture_time_s, rec.receive_time_s
    if isinstance(cap, bool) or isinstance(rtime, bool) or not isinstance(cap, (int, float)) or not isinstance(rtime, (int, float)):
        raise CorroborationError("non_finite", "timestamps must be numeric")
    if not (math.isfinite(cap) and math.isfinite(rtime)):
        raise CorroborationError("non_finite", "timestamps")

    try:
        pos_raw = tuple(rec.position)
        if len(pos_raw) != 3:
            raise CorroborationError("non_finite", "position length")
        pos = tuple(float(v) for v in pos_raw)
        if not all(math.isfinite(v) for v in pos):
            raise CorroborationError("non_finite", "position")
    except (TypeError, ValueError) as exc:
        raise CorroborationError("non_finite", "position") from exc

    # Canonical symmetric covariance: 6 floats (positive-definiteness checked separately in gate).
    try:
        r0, r1, r2 = rec.covariance
        cov_vals = tuple(float(x) for row in (r0, r1, r2) for x in row)
        if len(cov_vals) != 9:
            raise ValueError("cov length")
    except (TypeError, ValueError) as exc:
        raise CorroborationError("invalid_covariance", "expected 3x3") from exc
    if not all(math.isfinite(v) for v in cov_vals):
        raise CorroborationError("invalid_covariance", "non-finite covariance")
    c0 = cov_vals[0]
    c1 = 0.5 * (cov_vals[1] + cov_vals[3])
    c2 = 0.5 * (cov_vals[2] + cov_vals[6])
    c3 = cov_vals[4]
    c4 = 0.5 * (cov_vals[5] + cov_vals[7])
    c5 = cov_vals[8]

    # Bound raw sequence before building set (prevents unbounded upstream list DoS).
    ups = rec.upstream_sources
    if not isinstance(ups, (tuple, list)) or len(ups) > max_upstream:
        raise CorroborationError("upstream_bounds", f"upstream_sources raw count exceeds {max_upstream}")
    up_bytes_set = set()
    for u in ups:
        if not isinstance(u, str) or not u:
            raise CorroborationError("upstream_bounds", "upstream source ids must be non-empty strings")
        try:
            ub = u.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise CorroborationError("upstream_bounds", "upstream invalid utf-8") from exc
        if len(ub) > min(max_id_bytes, _ID_SLOT) or b"\x00" in ub:
            raise CorroborationError("upstream_bounds", "upstream source id exceeds byte bound")
        up_bytes_set.add(ub)
    up_sorted = sorted(up_bytes_set)  # canonical bytewise sort, deduplicated

    tail_parts = []
    for ub in up_sorted:
        tail_parts.append(bytes([len(ub)]))
        tail_parts.append(ub)

    fixed = _BODY_FIXED.pack(
        _WIRE_MAGIC, _KIND_TO_CODE[rec.kind], _CLOCK_TO_CODE[rec.clock_domain],
        _EVID_TO_CODE[rec.evidence_status], len(up_sorted),
        rec.sequence, rec.session_epoch, float(cap), float(rtime),
        pos[0], pos[1], pos[2], c0, c1, c2, c3, c4, c5,
        _slot64(rec.source_id, "source_id", allow_empty=False, max_bytes=max_id_bytes),
        _slot64(rec.independence_group, "independence_group", allow_empty=False, max_bytes=max_id_bytes),
        _slot64(rec.calibration_hash, "calibration_hash", max_bytes=max_id_bytes),
        _slot64(rec.map_id, "map_id", max_bytes=max_id_bytes),
    )
    if not tail_parts:
        return fixed
    return fixed + b"".join(tail_parts)


def _decode_body(body: bytes) -> EvidenceRecord:
    if len(body) < _MIN_BODY_BYTES:
        raise CorroborationError("wire_format", "truncated body")
    vals = _BODY_FIXED.unpack_from(body, 0)
    (magic, kc, cc, ec, up_count, seq, epoch, cap, rtime,
     px, py, pz, c0, c1, c2, c3, c4, c5,
     b_sid, b_grp, b_cal, b_map) = vals
    if magic != _WIRE_MAGIC:
        raise CorroborationError("wire_format", "bad magic")
    if kc not in _CODE_TO_KIND or cc not in _CODE_TO_CLOCK or ec not in _CODE_TO_EVID:
        raise CorroborationError("wire_format", "unknown enum code")
    if up_count > _MAX_UP_WIRE:
        raise CorroborationError("wire_format", "upstream count exceeds wire bound")
    sid = _slot64_decode(b_sid, "source_id", allow_empty=False)
    grp = _slot64_decode(b_grp, "independence_group", allow_empty=False)
    cal = _slot64_decode(b_cal, "calibration_hash")
    map_id = _slot64_decode(b_map, "map_id")

    ups = []
    off = _MIN_BODY_BYTES
    for _ in range(up_count):
        if off >= len(body):
            raise CorroborationError("wire_format", "truncated upstream tail")
        n = body[off]
        off += 1
        if n == 0 or n > _ID_SLOT or off + n > len(body):
            raise CorroborationError("wire_format", "bad upstream entry length")
        ub = body[off:off + n]
        try:
            us = ub.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise CorroborationError("wire_format", "upstream invalid utf-8") from exc
        ups.append(us)
        off += n
    if off != len(body):
        raise CorroborationError("wire_format", "trailing bytes after canonical body")

    cov = ((c0, c1, c2), (c1, c3, c4), (c2, c4, c5))
    return EvidenceRecord(
        source_id=sid, independence_group=grp, kind=_CODE_TO_KIND[kc],
        sequence=int(seq), session_epoch=int(epoch),
        capture_time_s=float(cap), receive_time_s=float(rtime),
        position=(float(px), float(py), float(pz)), covariance=cov,
        upstream_sources=tuple(ups), clock_domain=_CODE_TO_CLOCK[cc],
        calibration_hash=cal, map_id=map_id,
        evidence_status=_CODE_TO_EVID[ec], auth_tag="",
    )


@dataclass(frozen=True)
class EvidenceRecord:
    source_id: str
    independence_group: str
    kind: str
    sequence: int
    session_epoch: int
    capture_time_s: float
    receive_time_s: float
    position: tuple[float, float, float]
    covariance: tuple
    upstream_sources: tuple[str, ...]
    clock_domain: str = "simulation_relative"
    calibration_hash: str = ""
    map_id: str = ""
    evidence_status: str = "design-placeholder"
    auth_tag: str = ""

    def _body_bytes(self, *, max_upstream: int = _MAX_UP_WIRE, max_id_bytes: int = _ID_SLOT) -> bytes:
        return _encode_body(self, max_upstream=max_upstream, max_id_bytes=max_id_bytes)

    def canonical_bytes(self) -> bytes:
        """Domain-separated canonical binary payload bytes that HMAC authenticates."""
        return _HMAC_DOMAIN + self._body_bytes()

    def payload_dict(self) -> dict:
        return {
            "schema": RECORD_SCHEMA,
            "source_id": self.source_id,
            "independence_group": self.independence_group,
            "kind": self.kind,
            "sequence": self.sequence,
            "session_epoch": self.session_epoch,
            "capture_time_s": self.capture_time_s,
            "receive_time_s": self.receive_time_s,
            "position": [float(v) for v in self.position],
            "covariance": [[float(v) for v in row] for row in self.covariance],
            "upstream_sources": sorted(set(self.upstream_sources)),
            "clock_domain": self.clock_domain,
            "calibration_hash": self.calibration_hash,
            "map_id": self.map_id,
            "evidence_status": self.evidence_status,
        }

    def sign(self, key: bytes) -> "EvidenceRecord":
        if not isinstance(key, bytes) or len(key) < 16:
            raise ValueError("HMAC key must be bytes of at least 16 bytes")
        body = self._body_bytes()
        tag = hmac.digest(key, _HMAC_DOMAIN + body, "sha256").hex()
        return replace(self, auth_tag=tag)

    def to_wire(self, key: bytes) -> bytes:
        """Encode canonical binary frame = body || raw 32-byte HMAC-SHA-256 tag (single MTU)."""
        if not isinstance(key, bytes) or len(key) < 16:
            raise ValueError("HMAC key must be bytes of at least 16 bytes")
        body = self._body_bytes()
        return body + hmac.digest(key, _HMAC_DOMAIN + body, "sha256")

    @classmethod
    def from_wire(cls, data: bytes, key: bytes | None = None, *, verify_hmac: bool = True, max_bytes: int = MAX_WIRE_BYTES) -> "EvidenceRecord":
        """Verify HMAC on exact received bytes BEFORE struct unpacking (verify-before-parse)."""
        if not isinstance(data, (bytes, bytearray)):
            raise CorroborationError("wire_format", "wire input must be bytes")
        raw = bytes(data)
        if len(raw) < MIN_WIRE_BYTES or len(raw) > min(max_bytes, MAX_WIRE_BYTES):
            raise CorroborationError("wire_size", f"{len(raw)} bytes outside [{MIN_WIRE_BYTES}, {min(max_bytes, MAX_WIRE_BYTES)}]")
        body, tag = raw[:-32], raw[-32:]
        if verify_hmac:
            if key is None or not isinstance(key, bytes) or len(key) < 16:
                raise CorroborationError("config_error", "wire HMAC verify requires 16+ byte key")
            expected = hmac.digest(key, _HMAC_DOMAIN + body, "sha256")
            if not hmac.compare_digest(expected, tag):
                raise CorroborationError("unauthenticated", "wire HMAC mismatch")
        rec = _decode_body(body)
        if verify_hmac:
            rec = replace(rec, auth_tag=tag.hex())
        return rec


@dataclass(frozen=True)
class CorroborationConfig:
    max_age_s: float = 0.5
    max_transport_delay_s: float = 0.2
    max_position_trace_m2: float = 400.0
    min_groups: int = 2
    max_groups: int = 4
    max_sources_per_group: int = 3
    nis_gate: float = 11.3449  # chi-square df=3 at 99% confidence
    require_authentication: bool = True
    # Bounded hot-path resource limits (all defaults preserve small quorums).
    max_upstream_sources: int = 16
    max_id_bytes: int = 64
    max_tracked_sources: int = 4096
    schema: str = CONFIG_SCHEMA

    def validate(self) -> None:
        nums = (self.max_age_s, self.max_transport_delay_s, self.max_position_trace_m2, self.nis_gate)
        if any(not math.isfinite(v) or v <= 0.0 for v in nums):
            raise ValueError("corroboration numeric limits must be finite and positive")
        if not (1 <= self.min_groups <= self.max_groups):
            raise ValueError("require 1 <= min_groups <= max_groups")
        for k, lo, hi in (
            ("max_sources_per_group", 1, 64), ("max_upstream_sources", 1, _MAX_UP_WIRE),
            ("max_id_bytes", 8, _ID_SLOT), ("max_tracked_sources", 1, 1_000_000),
        ):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, int) or not (lo <= v <= hi):
                raise ValueError(f"{k} must be int in [{lo}, {hi}]")


def covariance_intersect(mean_a, cov_a, mean_b, cov_b, omega: float | None = None):
    """Two-estimate covariance intersection via precomputed 6-tuple information form.

    Minimizes log det(P_f) <=> maximizes det(P_f^-1) inside golden-section search,
    so zero matrix inversions run inside the search loop (only weighted sums and
    analytic scalar determinant). Returns (xf ndarray, pf ndarray, omega).
    """
    sa = _sym3_checked(cov_a)
    sb = _sym3_checked(cov_b)
    try:
        ma = (float(mean_a[0]), float(mean_a[1]), float(mean_a[2]))
        mb = (float(mean_b[0]), float(mean_b[1]), float(mean_b[2]))
    except (TypeError, IndexError, ValueError) as exc:
        raise CorroborationError("invalid_mean", "expected length-3 mean") from exc
    if not (all(math.isfinite(v) for v in ma) and all(math.isfinite(v) for v in mb)):
        raise CorroborationError("invalid_mean", "non-finite mean")

    ia = _inv3s(sa)
    ib = _inv3s(sb)
    ea = _matvec3s(ia, ma)
    eb = _matvec3s(ib, mb)
    if omega is None:
        ia0, ia1, ia2, ia3, ia4, ia5 = ia
        ib0, ib1, ib2, ib3, ib4, ib5 = ib
        gr = (math.sqrt(5.0) - 1.0) / 2.0
        lo, hi = 0.0, 1.0

        def neg_ldet_info(w: float) -> float:
            w1 = 1.0 - w
            c0 = w * ia0 + w1 * ib0
            c1 = w * ia1 + w1 * ib1
            c2 = w * ia2 + w1 * ib2
            c3 = w * ia3 + w1 * ib3
            c4 = w * ia4 + w1 * ib4
            c5 = w * ia5 + w1 * ib5
            det = c0 * (c3 * c5 - c4 * c4) - c1 * (c1 * c5 - c2 * c4) + c2 * (c1 * c4 - c2 * c3)
            return -math.log(max(det, 1e-300))

        c = hi - gr * (hi - lo)
        d = lo + gr * (hi - lo)
        fc = neg_ldet_info(c)
        fd = neg_ldet_info(d)
        for _ in range(40):
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - gr * (hi - lo)
                fc = neg_ldet_info(c)
            else:
                lo, c, fc = c, d, fd
                d = lo + gr * (hi - lo)
                fd = neg_ldet_info(d)
        omega = 0.5 * (lo + hi)

    omega = min(max(float(omega), 1e-6), 1.0 - 1e-6)
    w1 = 1.0 - omega
    pfi = (omega * ia[0] + w1 * ib[0], omega * ia[1] + w1 * ib[1], omega * ia[2] + w1 * ib[2],
           omega * ia[3] + w1 * ib[3], omega * ia[4] + w1 * ib[4], omega * ia[5] + w1 * ib[5])
    pf = _inv3s(pfi)
    xi = _matvec3s(pf, (omega * ea[0] + w1 * eb[0], omega * ea[1] + w1 * eb[1], omega * ea[2] + w1 * eb[2]))
    pf_mat = np.array([[pf[0], pf[1], pf[2]], [pf[1], pf[3], pf[4]], [pf[2], pf[4], pf[5]]], dtype=float)
    return np.array(xi, dtype=float), pf_mat, float(omega)


def _ci_weights_from_info(invs: list, n_groups: int, max_iter: int = 400, tol: float = 1e-11) -> list[float]:
    w = [1.0 / n_groups] * n_groups
    for _ in range(max_iter):
        pi = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        for wi, ic in zip(w, invs):
            pi[0] += wi * ic[0]; pi[1] += wi * ic[1]; pi[2] += wi * ic[2]
            pi[3] += wi * ic[3]; pi[4] += wi * ic[4]; pi[5] += wi * ic[5]
        pf = _inv3s(tuple(pi))
        grad = [-_tr_prod3s(pf, ic) for ic in invs]
        gm = sum(grad) / n_groups
        gshift = [g - gm for g in grad]
        max_g = max(abs(g) for g in gshift)
        if max_g < tol:
            break
        eta = 0.5 / (max_g + 1e-12)
        nw = [wi * math.exp(-eta * g) for wi, g in zip(w, gshift)]
        sw = sum(nw)
        w = [x / sw for x in nw]
    return w


def ci_group_weights(means_covs: list[tuple]) -> np.ndarray:
    """Convex optimization of simplex weights for K-group CI via precomputed info form."""
    k = len(means_covs)
    if k < 1:
        raise ValueError("means_covs must be non-empty")
    invs = [_inv3s(_sym3_checked(c)) for _, c in means_covs]
    return np.array(_ci_weights_from_info(invs, k), dtype=float)


@dataclass
class _GroupEntry:
    record: EvidenceRecord
    lineage: frozenset
    trace: float
    cov_s: tuple
    inv_s: tuple
    mean_t: tuple
    eta_t: tuple

    @classmethod
    def build(cls, rec: EvidenceRecord, cov_s: tuple, trace: float) -> "_GroupEntry":
        inv_s = _inv3s(cov_s)
        mean_t = (float(rec.position[0]), float(rec.position[1]), float(rec.position[2]))
        eta_t = _matvec3s(inv_s, mean_t)
        lineage = frozenset(rec.upstream_sources) | {rec.source_id}
        return cls(record=rec, lineage=lineage, trace=trace, cov_s=cov_s, inv_s=inv_s, mean_t=mean_t, eta_t=eta_t)


class CorroborationGate:
    """Stateful, fail-closed corroboration gate with HMAC, bounded lineage, and CI."""

    def __init__(self, config: CorroborationConfig | None = None, *, hmac_key: bytes | None = None):
        self.config = config or CorroborationConfig()
        self.config.validate()
        self._key = hmac_key
        # source_id -> (session_epoch, high_water_sequence), LRU insertion-ordered.
        self._seq_state: dict[str, tuple[int, int]] = {}
        self._groups: dict[str, _GroupEntry] = {}
        # group -> {source_id: (session_epoch, last_seen_s)}; stale pruned each cycle.
        self._group_members: dict[str, dict[str, tuple[int, float]]] = {}
        self._ops_since_prune = 0
        self._stats: Counter = Counter()
        self._stats.update({
            "ingests_accepted": 0, "rejected_auth": 0, "rejected_replay": 0,
            "rejected_epoch_rollback": 0, "rejected_stale_or_time": 0,
            "rejected_format_or_bounds": 0, "rejected_conflict": 0,
            "rejected_capacity": 0, "insufficient_group_events": 0, "query_expirations": 0,
        })

    @property
    def stats(self) -> dict:
        return dict(self._stats)

    def reset_session(self) -> None:
        self._seq_state.clear()
        self._groups.clear()
        self._group_members.clear()
        self._ops_since_prune = 0

    def _check_key(self) -> bytes:
        if self._key is None or not isinstance(self._key, bytes) or len(self._key) < 16:
            raise CorroborationError("config_error", "authenticated gate requires 16+ byte key")
        return self._key

    def _authenticate(self, rec: EvidenceRecord) -> None:
        if not self.config.require_authentication:
            return
        key = self._check_key()
        try:
            body = rec._body_bytes(max_upstream=self.config.max_upstream_sources, max_id_bytes=self.config.max_id_bytes)
        except CorroborationError as exc:
            raise CorroborationError("unauthenticated", f"non-canonical or out-of-bounds record: {exc.code}") from exc
        expected = hmac.digest(key, _HMAC_DOMAIN + body, "sha256")
        tag_s = rec.auth_tag
        if not isinstance(tag_s, str) or len(tag_s) != 64:
            raise CorroborationError("unauthenticated", rec.source_id)
        try:
            tag_b = bytes.fromhex(tag_s)
        except ValueError as exc:
            raise CorroborationError("unauthenticated", rec.source_id) from exc
        if not hmac.compare_digest(expected, tag_b):
            raise CorroborationError("unauthenticated", rec.source_id)

    def _evict_lru_candidate(self, cand_seq: dict, protected: set[str]) -> None:
        # Mutates candidate dict copy only, evicting oldest unprotected sources until below cap.
        while len(cand_seq) >= self.config.max_tracked_sources:
            victim = None
            for sid in cand_seq:  # insertion order == LRU age
                if sid not in protected:
                    victim = sid
                    break
            if victim is None:
                raise CorroborationError("source_capacity", "max_tracked_sources exhausted by active sources")
            del cand_seq[victim]

    def _fresh_group_members(self, group: str, epoch: int | None, now_s: float) -> dict[str, int]:
        gm = self._group_members.get(group, {})
        return {
            sid: ep for sid, (ep, seen_s) in gm.items()
            if (now_s - seen_s) <= self.config.max_age_s and (epoch is None or ep == epoch)
        }

    def _prune_member_bookkeeping(self, now_s: float) -> None:
        cutoff = self.config.max_age_s
        for g in list(self._group_members.keys()):
            gm = self._group_members[g]
            for sid in [s for s, (_, seen_s) in gm.items() if (now_s - seen_s) > cutoff]:
                del gm[sid]
            if not gm:
                del self._group_members[g]
        self._ops_since_prune = 0

    def _maybe_prune_members(self, now_s: float) -> None:
        # Amortized memory cleanup only; all membership/freshness checks always filter by age at query time.
        self._ops_since_prune += 1
        if self._ops_since_prune >= 32:
            self._prune_member_bookkeeping(now_s)

    def ingest(self, rec: EvidenceRecord, now_s: float) -> dict:
        try:
            return self._ingest_inner(rec, now_s, already_authenticated=False)
        except CorroborationError as exc:
            self._count_error(exc.code)
            raise

    def ingest_wire(self, data: bytes, now_s: float) -> dict:
        """Real-time ingress: bounded size -> HMAC on raw bytes -> decode -> ingest without re-HMAC."""
        try:
            if not self.config.require_authentication:
                raise CorroborationError("config_error", "ingest_wire is an authenticated-only ingress")
            key = self._check_key()
            if not isinstance(data, (bytes, bytearray)):
                raise CorroborationError("wire_format", "wire input must be bytes")
            raw = bytes(data)
            max_wire = min(_MIN_BODY_BYTES + self.config.max_upstream_sources * (_ID_SLOT + 1) + 32, MAX_WIRE_BYTES)
            if len(raw) < MIN_WIRE_BYTES or len(raw) > max_wire:
                raise CorroborationError("wire_size", f"{len(raw)} outside [{MIN_WIRE_BYTES}, {max_wire}]")
            body, tag = raw[:-32], raw[-32:]
            expected = hmac.digest(key, _HMAC_DOMAIN + body, "sha256")
            if not hmac.compare_digest(expected, tag):
                raise CorroborationError("unauthenticated", "wire HMAC mismatch")
            rec = _decode_body(body)
            return self._ingest_inner(rec, now_s, already_authenticated=True)
        except CorroborationError as exc:
            self._count_error(exc.code)
            raise

    def _count_error(self, code: str) -> None:
        if code in ("unauthenticated", "config_error"):
            self._stats["rejected_auth"] += 1
        elif code == "replay":
            self._stats["rejected_replay"] += 1
        elif code == "epoch_rollback":
            self._stats["rejected_epoch_rollback"] += 1
        elif code in ("stale", "future_timestamp", "clock_skew_or_delay", "non_finite"):
            self._stats["rejected_stale_or_time"] += 1
        elif code == "conflicting_evidence":
            self._stats["rejected_conflict"] += 1
        elif code in ("group_capacity", "source_capacity"):
            self._stats["rejected_capacity"] += 1
        elif code == "insufficient_groups":
            self._stats["insufficient_group_events"] += 1
        else:
            self._stats["rejected_format_or_bounds"] += 1

    def _ingest_inner(self, rec: EvidenceRecord, now_s: float, *, already_authenticated: bool) -> dict:
        now_s = float(now_s)
        if not math.isfinite(now_s):
            raise CorroborationError("non_finite", "now_s")
        if not isinstance(rec, EvidenceRecord):
            raise CorroborationError("record_format", "expected EvidenceRecord")
        # Bounded scalar/upstream validation before HMAC canonicalization or non-auth ingest.
        if isinstance(rec.sequence, bool) or not isinstance(rec.sequence, int) or not (0 <= rec.sequence < (1 << 64)):
            raise CorroborationError("invalid_sequence", "sequence must be uint64 integer")
        if isinstance(rec.session_epoch, bool) or not isinstance(rec.session_epoch, int) or not (0 <= rec.session_epoch < (1 << 32)):
            raise CorroborationError("invalid_epoch", "session_epoch must be uint32 integer")
        ups = rec.upstream_sources
        if not isinstance(ups, (tuple, list)) or len(ups) > self.config.max_upstream_sources:
            raise CorroborationError("upstream_bounds", "upstream_sources count exceeds bound")
        for u in ups:
            if not isinstance(u, str) or not u:
                raise CorroborationError("upstream_bounds", "upstream ids must be non-empty strings")
            try:
                u_len = len(u.encode("utf-8", errors="strict"))
            except UnicodeEncodeError as exc:
                raise CorroborationError("upstream_bounds", "upstream id invalid utf-8") from exc
            if u_len > self.config.max_id_bytes or "\x00" in u:
                raise CorroborationError("upstream_bounds", "upstream id byte bound")
        if not already_authenticated:
            # Cheap static field checks + bounds BEFORE canonicalization/HMAC.
            if rec.clock_domain not in _CLOCKS:
                raise CorroborationError("clock_domain", f"unsupported {rec.clock_domain}")
            if rec.kind not in _KINDS:
                raise CorroborationError("kind", rec.kind)
            if rec.evidence_status not in _EVIDENCE:
                raise CorroborationError("evidence_status", rec.evidence_status)
            self._authenticate(rec)

        # Reject non-canonical/oversize fields early regardless of auth mode.
        max_id = self.config.max_id_bytes
        try:
            sid_len = len(rec.source_id.encode("utf-8", errors="strict")) if isinstance(rec.source_id, str) else -1
            grp_len = len(rec.independence_group.encode("utf-8", errors="strict")) if isinstance(rec.independence_group, str) else -1
        except UnicodeEncodeError as exc:
            raise CorroborationError("record_format", "id utf-8 encode failed") from exc
        if sid_len < 1 or sid_len > max_id:
            raise CorroborationError("record_format", "source_id bounds")
        if grp_len < 1 or grp_len > max_id:
            raise CorroborationError("record_format", "independence_group bounds")

        for name, val in (("capture_time_s", rec.capture_time_s), ("receive_time_s", rec.receive_time_s)):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise CorroborationError("non_finite", name)
        if rec.capture_time_s > now_s or rec.receive_time_s < rec.capture_time_s or rec.receive_time_s > now_s + self.config.max_transport_delay_s:
            raise CorroborationError("future_timestamp", rec.source_id)
        if now_s - rec.capture_time_s > self.config.max_age_s:
            raise CorroborationError("stale", rec.source_id)
        if rec.receive_time_s - rec.capture_time_s > self.config.max_transport_delay_s:
            raise CorroborationError("clock_skew_or_delay", rec.source_id)

        try:
            if len(rec.position) != 3:
                raise CorroborationError("non_finite", "position length")
            pos_t = (float(rec.position[0]), float(rec.position[1]), float(rec.position[2]))
        except (TypeError, ValueError) as exc:
            raise CorroborationError("non_finite", "position") from exc
        if not (math.isfinite(pos_t[0]) and math.isfinite(pos_t[1]) and math.isfinite(pos_t[2])):
            raise CorroborationError("non_finite", "position")
        cov_s = _sym3_checked(rec.covariance)
        trace = cov_s[0] + cov_s[3] + cov_s[5]
        if trace <= 0.0 or trace > self.config.max_position_trace_m2:
            raise CorroborationError("invalid_variance", f"trace={trace:.3f}")

        # Lexicographic (session_epoch, sequence) anti-replay per source (O(sources) state).
        prev = self._seq_state.get(rec.source_id)
        if prev is not None:
            last_ep, last_seq = prev
            if rec.session_epoch < last_ep:
                raise CorroborationError("epoch_rollback", f"{rec.session_epoch} < {last_ep}")
            if rec.session_epoch == last_ep and rec.sequence <= last_seq:
                raise CorroborationError("replay", f"seq {rec.sequence} <= {last_seq}")

        # Build non-mutating candidate state from currently unexpired groups.
        base_groups = {g: e for g, e in self._groups.items() if (now_s - e.record.capture_time_s) <= self.config.max_age_s}
        if rec.independence_group not in base_groups and len(base_groups) >= self.config.max_groups:
            raise CorroborationError("group_capacity", rec.independence_group)
        epoch_members = self._fresh_group_members(rec.independence_group, rec.session_epoch, now_s)
        if rec.source_id not in epoch_members and len(epoch_members) >= self.config.max_sources_per_group:
            raise CorroborationError("source_capacity", rec.source_id)

        cand_seq = None
        if prev is None and len(self._seq_state) >= self.config.max_tracked_sources:
            cand_seq = dict(self._seq_state)
            protected = {e.record.source_id for e in base_groups.values()}
            for g in self._group_members:
                protected.update(self._fresh_group_members(g, None, now_s).keys())
            self._evict_lru_candidate(cand_seq, protected)

        cand_entry = _GroupEntry.build(rec, cov_s, trace)
        cand_groups = dict(base_groups)
        existing = cand_groups.get(rec.independence_group)
        if existing is None or trace < existing.trace:
            cand_groups[rec.independence_group] = cand_entry

        # Evaluate candidate state BEFORE committing group representative on conflict.
        try:
            estimate = self._evaluate_groups(cand_groups, now_s)
        except CorroborationError as exc:
            if exc.code == "conflicting_evidence":
                # Non-poisoning rejection: leave accepted group reps and replay sequence untouched.
                raise
            if exc.code != "insufficient_groups":
                raise
            # Preserve original quorum-warming semantics: insufficient quorum caches first group.
            estimate = None
            insufficient_err = exc
        else:
            insufficient_err = None

        # Commit replay state and membership bookkeeping atomically after checks.
        if cand_seq is not None:
            self._seq_state = cand_seq
        self._seq_state.pop(rec.source_id, None)
        self._seq_state[rec.source_id] = (int(rec.session_epoch), int(rec.sequence))
        self._group_members.setdefault(rec.independence_group, {})[rec.source_id] = (int(rec.session_epoch), now_s)
        self._maybe_prune_members(now_s)
        self._groups = cand_groups

        if insufficient_err is not None:
            raise insufficient_err
        self._stats["ingests_accepted"] += 1
        return estimate

    def _group_sources(self, group: str, epoch: int) -> set[str]:
        return {sid for sid, (ep, _seen) in self._group_members.get(group, {}).items() if ep == epoch}

    def _evaluate_groups(self, groups: dict, now_s: float) -> dict:
        reps = sorted(groups.values(), key=lambda e: e.trace)
        used: list[_GroupEntry] = []
        lineage_union: set[str] = set()
        lineage_suppressed = 0
        used_maps: set[str] = set()
        for e in reps:
            if e.lineage & lineage_union:
                lineage_suppressed += 1
                continue
            if e.record.map_id and used_maps and e.record.map_id not in used_maps:
                lineage_suppressed += 1
                continue
            used.append(e)
            lineage_union |= e.lineage
            if e.record.map_id:
                used_maps.add(e.record.map_id)

        if len(used) < self.config.min_groups:
            raise CorroborationError("insufficient_groups", f"{len(used)} < {self.config.min_groups}")

        # Pairwise Mahalanobis NIS via scalar symmetric 3x3 primitives (no NumPy solve overhead).
        max_nis = 0.0
        n = len(used)
        for i in range(n):
            mi = used[i].mean_t
            pi = used[i].cov_s
            for j in range(i + 1, n):
                mj = used[j].mean_t
                pj = used[j].cov_s
                ps = (pi[0] + pj[0], pi[1] + pj[1], pi[2] + pj[2], pi[3] + pj[3], pi[4] + pj[4], pi[5] + pj[5])
                diff = (mi[0] - mj[0], mi[1] - mj[1], mi[2] - mj[2])
                inv_ps = _inv3s(ps)
                v = _matvec3s(inv_ps, diff)
                nis = diff[0] * v[0] + diff[1] * v[1] + diff[2] * v[2]
                if nis > max_nis:
                    max_nis = nis
        if max_nis > self.config.nis_gate:
            p_val = chi2_sf(max_nis, 3)
            raise CorroborationError("conflicting_evidence", f"max_pair_nis={max_nis:.3f} > {self.config.nis_gate:.3f} (p={p_val:.3g})")
        p_value = chi2_sf(max_nis, 3)

        if n == 1:
            pos_f = used[0].mean_t
            cov_s = used[0].cov_s
        elif n == 2:
            # Direct CI on precomputed info vectors (no duplicate validation/inverse outside helper).
            ia, ib = used[0].inv_s, used[1].inv_s
            ea, eb = used[0].eta_t, used[1].eta_t
            ia0, ia1, ia2, ia3, ia4, ia5 = ia
            ib0, ib1, ib2, ib3, ib4, ib5 = ib
            gr = (math.sqrt(5.0) - 1.0) / 2.0
            lo, hi = 0.0, 1.0

            def neg_ldet(w):
                w1 = 1.0 - w
                c0 = w * ia0 + w1 * ib0
                c1 = w * ia1 + w1 * ib1
                c2 = w * ia2 + w1 * ib2
                c3 = w * ia3 + w1 * ib3
                c4 = w * ia4 + w1 * ib4
                c5 = w * ia5 + w1 * ib5
                det = c0 * (c3 * c5 - c4 * c4) - c1 * (c1 * c5 - c2 * c4) + c2 * (c1 * c4 - c2 * c3)
                return -math.log(max(det, 1e-300))

            c = hi - gr * (hi - lo)
            d = lo + gr * (hi - lo)
            fc = neg_ldet(c)
            fd = neg_ldet(d)
            for _ in range(40):
                if fc < fd:
                    hi, d, fd = d, c, fc
                    c = hi - gr * (hi - lo)
                    fc = neg_ldet(c)
                else:
                    lo, c, fc = c, d, fd
                    d = lo + gr * (hi - lo)
                    fd = neg_ldet(d)
            omega = min(max(0.5 * (lo + hi), 1e-6), 1.0 - 1e-6)
            w1 = 1.0 - omega
            pfi = (omega * ia0 + w1 * ib0, omega * ia1 + w1 * ib1, omega * ia2 + w1 * ib2,
                   omega * ia3 + w1 * ib3, omega * ia4 + w1 * ib4, omega * ia5 + w1 * ib5)
            cov_s = _inv3s(pfi)
            pos_f = _matvec3s(cov_s, (omega * ea[0] + w1 * eb[0], omega * ea[1] + w1 * eb[1], omega * ea[2] + w1 * eb[2]))
        else:
            invs = [e.inv_s for e in used]
            weights = _ci_weights_from_info(invs, n)
            pi = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            eta_sum = [0.0, 0.0, 0.0]
            for wi, ic, e in zip(weights, invs, (u.eta_t for u in used)):
                for j in range(6):
                    pi[j] += wi * ic[j]
                for j in range(3):
                    eta_sum[j] += wi * e[j]
            cov_s = _inv3s(tuple(pi))
            pos_f = _matvec3s(cov_s, tuple(eta_sum))

        cov_list = _cov6_to_mat6_list(cov_s)
        total_sources = sum(
            sum(1 for _ep, seen in self._group_members.get(u.record.independence_group, {}).values() if (now_s - seen) <= self.config.max_age_s)
            for u in used
        )
        status = "measured" if all(u.record.evidence_status == "measured" for u in used) else "design-placeholder"
        latest_cap = max(u.record.capture_time_s for u in used)
        return {
            "schema": ESTIMATE_SCHEMA,
            "position": (float(pos_f[0]), float(pos_f[1]), float(pos_f[2])),
            "covariance": [[float(v) for v in row] for row in cov_list],
            "groups_used": len(used),
            "groups": [u.record.independence_group for u in used],
            "lineage_conflicts_suppressed": lineage_suppressed,
            "same_group_sources_coalesced": max(0, total_sources - len(used)),
            "max_pair_nis": float(max_nis),
            "consistency_p_value": float(p_value),
            "latest_capture_time_s": float(latest_cap),
            "evidence_status": status,
            "shadow_only": True,
        }

    def corroborate(self, now_s: float) -> dict:
        now_s = float(now_s)
        if not math.isfinite(now_s):
            raise CorroborationError("non_finite", "now_s")
        expired = [g for g, e in self._groups.items() if (now_s - e.record.capture_time_s) > self.config.max_age_s]
        for g in expired:
            del self._groups[g]
        self._stats["query_expirations"] += len(expired)
        self._prune_member_bookkeeping(now_s)
        try:
            return self._evaluate_groups(self._groups, now_s)
        except CorroborationError as exc:
            self._count_error(exc.code)
            raise


def dissemination_decision(
    data_class: str,
    previous_value: float | None,
    new_value: float,
    last_sent_s: float | None,
    now_s: float,
    interval_s: float,
    change_threshold: float,
) -> str:
    """Latest-value sharing: send on change or periodic keyframe; coalesce otherwise."""
    if data_class not in _CLASSES:
        raise ValueError(f"unsupported data_class {data_class}")
    if not all(math.isfinite(v) for v in (new_value, interval_s, change_threshold)):
        return "invalid"
    if change_threshold < 0.0 or interval_s <= 0.0 or now_s < 0.0:
        return "invalid"
    if last_sent_s is not None and last_sent_s > now_s:
        return "invalid"
    due = last_sent_s is None or (now_s - last_sent_s) >= interval_s
    changed = previous_value is None or not math.isfinite(previous_value) or abs(new_value - previous_value) >= change_threshold
    if due or changed:
        return "send_now"
    if data_class == "video":
        return "suppress"
    return "coalesce"
