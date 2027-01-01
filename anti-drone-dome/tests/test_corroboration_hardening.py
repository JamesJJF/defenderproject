"""Tests for bounded military-grade corroboration hardening and hot-path efficiency."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sensors.corroboration import (
    MAX_WIRE_BYTES,
    MIN_WIRE_BYTES,
    CorroborationConfig,
    CorroborationError,
    CorroborationGate,
    EvidenceRecord,
    _HMAC_DOMAIN,
    chi2_quantile,
    chi2_sf,
    covariance_intersect,
    ci_group_weights,
)

KEY = b"0123456789abcdef0123456789abcdef"


def _rec(group="g1", src="s1", seq=1, epoch=1, pos=(0.0, 0.0, 0.0), var=1.0, now=10.0, upstream=None, **kw):
    base = dict(
        source_id=src, independence_group=group, kind="independent_estimate", sequence=seq, session_epoch=epoch,
        capture_time_s=now - 0.02, receive_time_s=now - 0.01, position=tuple(pos),
        covariance=tuple(tuple(var if i == j else 0.0 for j in range(3)) for i in range(3)),
        upstream_sources=tuple(upstream if upstream is not None else (src,)),
        clock_domain="ptp_tai", calibration_hash="cal-1234", map_id="m1", evidence_status="measured",
    )
    base.update(kw)
    return EvidenceRecord(**base).sign(KEY)


def _ingest_warm(g, now=10.0):
    # Pre-establish clean g1 state (first group raises insufficient_groups by design).
    with pytest.raises(CorroborationError) as ei:
        g.ingest(_rec("g1", "s1", 1, pos=(0.0, 0.0, 0.0), var=2.0, now=now), now)
    assert ei.value.code == "insufficient_groups"


# ---------------------------------------------------------------------------
# Canonical binary HMAC and single-MTU wire framing
# ---------------------------------------------------------------------------


def test_wire_roundtrip_canonical_and_single_mtu():
    rec = _rec(upstream=("camA", "imuA", "camA"))
    wire = rec.to_wire(KEY)
    assert len(wire) <= 1500, f"frame must fit single Ethernet MTU: {len(wire)}"
    assert MIN_WIRE_BYTES <= len(wire) <= MAX_WIRE_BYTES

    decoded = EvidenceRecord.from_wire(wire, KEY)
    assert decoded.upstream_sources == ("camA", "imuA")  # canonical dedup + sort
    assert decoded.position == rec.position
    assert decoded.sequence == rec.sequence
    assert decoded.session_epoch == rec.session_epoch
    # Byte-identical canonical re-encoding
    assert decoded.to_wire(KEY) == wire

    # Equivalent records with different upstream order/duplicates produce identical bytes.
    r_a = _rec(upstream=("b", "a", "a"))
    r_b = _rec(upstream=("a", "b"))
    assert r_a.to_wire(KEY) == r_b.to_wire(KEY)
    assert r_a.sign(KEY).auth_tag == r_b.sign(KEY).auth_tag


def test_verify_before_parse_on_garbage_and_tampered_frames():
    g = CorroborationGate(hmac_key=KEY)
    # Random non-parseable payload of valid frame length with wrong tag -> unauthenticated, never parser error.
    fake_body = b"\xff" * 380
    import hmac, hashlib
    fake_wire = fake_body + hmac.digest(b"wrong-key-123456789", _HMAC_DOMAIN + fake_body, "sha256")
    with pytest.raises(CorroborationError) as ei:
        g.ingest_wire(fake_wire, 10.0)
    assert ei.value.code == "unauthenticated"

    # Even a tag computed for the right HMAC key over non-canonical trailing garbage fails canonical check AFTER auth.
    body = _rec()._body_bytes() + b"\x00"
    noncanon_wire = body + hmac.digest(KEY, _HMAC_DOMAIN + body, "sha256")
    with pytest.raises(CorroborationError) as ei2:
        EvidenceRecord.from_wire(noncanon_wire, KEY)
    assert ei2.value.code == "wire_format"

    # Single-bit tamper at several offsets in a real frame is caught before decode.
    w = bytearray(_rec().to_wire(KEY))
    for idx in (0, 10, 100, len(w) - 1):
        tam = bytearray(w)
        tam[idx] ^= 0x40
        with pytest.raises(CorroborationError) as ei3:
            g.ingest_wire(bytes(tam), 10.0)
        assert ei3.value.code == "unauthenticated"

    # Oversize/truncated frames rejected by bounds check without reading payload.
    with pytest.raises(CorroborationError):
        g.ingest_wire(b"tiny", 10.0)
    assert g.stats["rejected_auth"] >= 5
    assert g.stats["ingests_accepted"] == 0


def test_ingest_wire_matches_ingest_output_and_no_double_hmac_semantics():
    g_wire = CorroborationGate(hmac_key=KEY)
    g_obj = CorroborationGate(hmac_key=KEY)
    records = [
        _rec("g1", "s1", 1, pos=(0.0, 0.0, 0.0), var=2.0),
        _rec("g2", "s2", 1, pos=(0.2, -0.1, 0.05), var=3.0),
        _rec("g3", "s3", 1, pos=(-0.1, 0.15, -0.05), var=2.5),
    ]
    outs_w, outs_o = [], []
    for r in records:
        try:
            outs_w.append(g_wire.ingest_wire(r.to_wire(KEY), 10.0))
        except CorroborationError as e:
            assert e.code == "insufficient_groups"
        try:
            outs_o.append(g_obj.ingest(r, 10.0))
        except CorroborationError as e:
            assert e.code == "insufficient_groups"
    est_w = g_wire.corroborate(10.0)
    est_o = g_obj.corroborate(10.0)
    assert est_w == est_o
    assert est_w["groups_used"] == 3 and est_w["evidence_status"] == "measured" and est_w["shadow_only"] is True


# ---------------------------------------------------------------------------
# Lexicographic anti-replay, bounded source table, and epoch bounds
# ---------------------------------------------------------------------------


def test_epoch_rollback_rejected_and_epoch_churn_memory_bounded():
    cfg = CorroborationConfig(min_groups=1, max_age_s=0.5)
    g = CorroborationGate(cfg, hmac_key=KEY)
    g.ingest(_rec("g1", "s1", 5, epoch=2, now=10.0), 10.0)

    # Rollback to older epoch must fail even with high sequence and valid HMAC.
    with pytest.raises(CorroborationError) as ei:
        g.ingest(_rec("g1", "s1", 999, epoch=1, now=10.05), 10.05)
    assert ei.value.code == "epoch_rollback"
    # Same-epoch replay/lower seq rejected and sequence state NOT advanced by rejected frame.
    with pytest.raises(CorroborationError) as ei2:
        g.ingest(_rec("g1", "s1", 5, epoch=2, now=10.06), 10.06)
    assert ei2.value.code == "replay"
    # Legitimate next sequence still works.
    g.ingest(_rec("g1", "s1", 6, epoch=2, now=10.07), 10.07)

    # 2,000 epoch increments from same source -> exactly 1 per-source sequence entry and 1 member entry.
    for ep in range(3, 2003):
        g.ingest(_rec("g1", "s1", 1, epoch=ep, now=10.08), 10.08)
    assert len(g._seq_state) == 1
    assert len(g._group_members) == 1
    assert len(g._group_members["g1"]) == 1
    assert g.stats["rejected_epoch_rollback"] == 1
    assert g.stats["rejected_replay"] == 1


def test_sequence_epoch_types_and_bounds_strict():
    g = CorroborationGate(CorroborationConfig(require_authentication=False))
    for bad_seq in (-1, 1.5, True, "3", 1 << 64):
        with pytest.raises(CorroborationError):
            g.ingest(replace(_rec(), sequence=bad_seq, auth_tag=""), 10.0)
    for bad_ep in (-1, 1.25, True, 1 << 32):
        with pytest.raises(CorroborationError):
            g.ingest(replace(_rec(), session_epoch=bad_ep, auth_tag=""), 10.0)
    assert len(g._seq_state) == 0


def test_lru_source_table_never_silently_evicts_active_sources():
    cfg = CorroborationConfig(min_groups=1, max_tracked_sources=3, max_age_s=0.5)
    g = CorroborationGate(cfg, hmac_key=KEY)
    # 3 distinct groups/sources active in group reps.
    for i in range(3):
        g.ingest(_rec(f"g{i}", f"s{i}", 1, pos=(float(i) * 0.1, 0.0, 0.0), now=10.0), 10.0)
    # 4th new source arrives while 3 slots are occupied by active sources -> fail-closed source_capacity.
    with pytest.raises(CorroborationError) as ei:
        g.ingest(_rec("g3", "s3", 1, pos=(0.2, 0.0, 0.0), now=10.05), 10.05)
    assert ei.value.code == "source_capacity"
    assert g.stats["rejected_capacity"] == 1

    # After sources age out (stale group members no longer protected), new source may enter via LRU eviction
    # and sequence table never exceeds max_tracked_sources.
    est = g.ingest(_rec("g3", "s3", 1, pos=(0.2, 0.0, 0.0), now=11.0), 11.0)
    assert est["groups_used"] >= 1
    assert len(g._seq_state) <= 3


# ---------------------------------------------------------------------------
# Conflict non-poisoning and freshness/DoS hardening
# ---------------------------------------------------------------------------


def test_nis_conflict_does_not_poison_group_or_consume_sequence():
    g = CorroborationGate(hmac_key=KEY)
    _ingest_warm(g, 10.0)
    g.ingest(_rec("g2", "s2", 1, pos=(0.2, 0.1, -0.05), var=2.5, now=10.0), 10.0)
    clean_before = g.corroborate(10.0)

    # Precision outlier with tiny covariance trace attempts to overwrite g1 representative with 200 m offset.
    bad = _rec("g1", "s1", 2, pos=(200.0, 0.0, 0.0), var=0.01, now=10.05)
    with pytest.raises(CorroborationError) as ei:
        g.ingest(bad, 10.05)
    assert ei.value.code == "conflicting_evidence"

    # Immediately afterwards, gate still serves clean fused state (no poisoned slot).
    clean_after = g.corroborate(10.05)
    assert clean_after["groups_used"] == 2
    assert clean_after["position"] == pytest.approx(clean_before["position"], abs=1e-9)
    # Rejected conflict did not consume sequence 2 for s1: sequence tracker still at 1.
    assert g._seq_state["s1"] == (1, 1)
    # Sending legitimate next sequence 2 close to consensus works immediately.
    ok = g.ingest(_rec("g1", "s1", 2, pos=(0.1, 0.0, 0.0), var=2.0, now=10.06), 10.06)
    assert ok["groups_used"] == 2


def test_nan_now_rejected_and_upstream_and_string_bounds_enforced():
    g = CorroborationGate(hmac_key=KEY)
    _ingest_warm(g, 10.0)
    for nan_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(CorroborationError) as ei:
            g.corroborate(nan_val)
        assert ei.value.code == "non_finite"

    # sign() refuses over-bound upstream or overlong IDs.
    with pytest.raises(CorroborationError):
        replace(_rec(), upstream_sources=tuple(f"s{i}" for i in range(100))).sign(KEY)
    with pytest.raises(CorroborationError):
        replace(_rec(), source_id="x" * 100).sign(KEY)

    # Non-auth path also enforces upstream bounds without HMAC.
    gn = CorroborationGate(CorroborationConfig(require_authentication=False))
    with pytest.raises(CorroborationError) as ei2:
        gn.ingest(replace(_rec(), upstream_sources=tuple(f"s{i}" for i in range(100)), auth_tag=""), 10.0)
    assert ei2.value.code == "upstream_bounds"
    assert len(gn._seq_state) == 0


def test_config_bounds_validation():
    with pytest.raises(ValueError):
        CorroborationConfig(max_upstream_sources=100).validate()
    with pytest.raises(ValueError):
        CorroborationConfig(max_tracked_sources=0).validate()
    with pytest.raises(ValueError):
        CorroborationConfig(max_id_bytes=0).validate()


# ---------------------------------------------------------------------------
# Numerical parity and exact CI / chi-square math
# ---------------------------------------------------------------------------


def test_covariance_intersect_matches_numpy_reference_fixed_omega():
    rng = np.random.default_rng(123)
    for _ in range(20):
        A = rng.normal(size=(3, 3)); pa = A @ A.T + np.eye(3) * 1.5
        B = rng.normal(size=(3, 3)); pb = B @ B.T + np.eye(3) * 1.5
        ma, mb = rng.normal(size=3) * 10, rng.normal(size=3) * 10
        w = 0.37
        xf, pf, _ = covariance_intersect(ma, pa, mb, pb, omega=w)
        pinv = w * np.linalg.inv(pa) + (1 - w) * np.linalg.inv(pb)
        pf_ref = np.linalg.inv(pinv)
        xf_ref = pf_ref @ (w * np.linalg.solve(pa, ma) + (1 - w) * np.linalg.solve(pb, mb))
        assert np.allclose(pf, pf_ref, rtol=1e-11, atol=1e-12)
        assert np.allclose(xf, xf_ref, rtol=1e-11, atol=1e-12)
        assert abs(np.trace(pf) - np.trace(pf_ref)) < 1e-9


def test_golden_omega_minimizes_logdet_near_grid_optimum():
    rng = np.random.default_rng(99)
    A = rng.normal(size=(3, 3)); pa = A @ A.T + np.eye(3)
    B = rng.normal(size=(3, 3)); pb = B @ B.T + np.eye(3) * 3
    _, _, w_gold = covariance_intersect((0, 0, 0), pa, (5, 2, -1), pb)

    def logdet_p(w):
        p = np.linalg.inv(w * np.linalg.inv(pa) + (1 - w) * np.linalg.inv(pb))
        _, ld = np.linalg.slogdet(p)
        return ld

    grid_best = min(logdet_p(w) for w in np.linspace(0.001, 0.999, 2001))
    assert logdet_p(w_gold) <= grid_best + 1e-6


def test_ci_group_weights_converge_and_ci_covariance_is_spd():
    rng = np.random.default_rng(2024)
    for k in (2, 3, 4):
        mcs = []
        for _ in range(k):
            M = rng.normal(size=(3, 3))
            mcs.append((rng.normal(size=3), M @ M.T + np.eye(3) * 2.0))
        w = ci_group_weights(mcs)
        assert abs(float(np.sum(w)) - 1.0) < 1e-12
        assert np.all(w > 0.0)
        # Compare fused log-det objective against 400-iteration reference exponentiated gradient
        inv_covs = [np.linalg.inv(c) for _, c in mcs]
        w_ref = np.full(k, 1.0 / k)
        for _ in range(400):
            p_inv = sum(wi * ci for wi, ci in zip(w_ref, inv_covs))
            pf = np.linalg.inv(p_inv)
            grad = np.array([-float(np.trace(pf @ ci)) for ci in inv_covs])
            gshift = grad - np.mean(grad)
            eta = 0.5 / (float(np.max(np.abs(gshift))) + 1e-12)
            w_ref = w_ref * np.exp(-eta * gshift)
            w_ref /= np.sum(w_ref)
        assert np.allclose(w, w_ref, atol=1e-6), f"k={k} w={w} ref={w_ref}"


def test_chi2_closed_forms_monotonic_and_quantile_cache():
    for df in (1, 2, 3, 4, 7):
        xs = [0.1, 1.0, 3.0, 8.0, 15.0, 30.0]
        vals = [chi2_sf(x, df) for x in xs]
        assert all(0.0 <= v <= 1.0 for v in vals)
        assert all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))
    chi2_quantile.cache_clear()
    q1 = chi2_quantile(0.99, 3)
    q2 = chi2_quantile(0.99, 3)
    assert q1 == q2 and abs(q1 - 11.3448667) < 1e-6
    assert chi2_quantile.cache_info().hits >= 1



def test_loopback_bench_modes_and_hmac_run_end_to_end():
    from scripts.run_link_loopback_bench import _hmac_bench, _run_mode
    hb = _hmac_bench(50)
    assert hb["verify_success_count"] == 50 and hb["sign_us_mean"] > 0
    r_c = _run_mode("coalesced", 0.5)
    assert r_c["safety_critical_probes"]["sent_probes"] > 0
    assert r_c["safety_critical_probes"]["received_echo_probes"] > 0
    r_u = _run_mode("unthrottled", 0.5)
    assert r_u["safety_critical_probes"]["sent_probes"] > 0
