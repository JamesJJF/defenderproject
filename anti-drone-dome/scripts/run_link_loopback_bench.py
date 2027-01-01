#!/usr/bin/env python3
"""Software UDP loopback RTT, connectivity, and traffic-coalescing benchmark.

Schema: aegis.link-loopback-bench.v1

Scope honesty:
- Measures REAL UDP socket send/echo round-trip times on 127.0.0.1 between two
  threads, preceded by an explicit finite-buffer token-bucket link queue in the
  sender path modelling a constrained shared datalink (serialization delay +
  buffer overflow drops).
- This is NOT a physical radio/Ethernet link measurement and is labelled
  `software_udp_loopback_with_token_bucket_model` in every output block.
"""
from __future__ import annotations

import argparse
import hmac
import json
import math
import socket
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sensors.corroboration import EvidenceRecord, dissemination_decision

SCHEMA = "aegis.link-loopback-bench.v1"
HDR = struct.Struct("!cIQ")  # kind ('P' probe, 'B' bulk), seq uint32, send_ns uint64


def _pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    return s[max(0, min(len(s) - 1, int(math.ceil(p / 100.0 * len(s))) - 1))]


def _hmac_bench(n=2000):
    key = b"0123456789abcdef0123456789abcdef"
    rec = EvidenceRecord(
        source_id="lidar_front", independence_group="lidar", kind="independent_estimate",
        sequence=1, session_epoch=1, capture_time_s=10.0, receive_time_s=10.01,
        position=(12.3, -4.5, 30.1), covariance=((1.0, 0.0, 0.0), (0.0, 1.2, 0.0), (0.0, 0.0, 1.5)),
        upstream_sources=("lidar_front",), clock_domain="ptp_tai", calibration_hash="calib-demo",
    )
    t0 = time.perf_counter_ns()
    for _ in range(n):
        rec.sign(key)
    sign_ns = (time.perf_counter_ns() - t0) / n
    signed = rec.sign(key)
    body = signed._body_bytes()
    tag_expected = bytes.fromhex(signed.auth_tag)
    t1 = time.perf_counter_ns()
    ok = 0
    for _ in range(n):
        tag = hmac.digest(key, b"AEGIS.CORROBORATION.RECORD.v1\x00" + body, "sha256")
        if hmac.compare_digest(tag, tag_expected):
            ok += 1
    verify_ns = (time.perf_counter_ns() - t1) / n
    return {
        "iterations": n, "sign_us_mean": sign_ns / 1000.0, "verify_us_mean": verify_ns / 1000.0,
        "verify_success_count": ok, "algorithm": "HMAC-SHA256 over domain-separated canonical binary payload",
    }


def _run_mode(mode: str, duration_s: float, link_rate_bps: float = 1_500_000, queue_cap_pkts: int = 64):
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    server.settimeout(0.2)
    server_port = server.getsockname()[1]

    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client.bind(("127.0.0.1", 0))
    client.setblocking(False)

    stop = threading.Event()
    server_rx = [0]
    lock = threading.Lock()
    queue = deque()  # (payload_bytes, enqueue_perf_ns)

    rtts_ms = []
    sent_probes = [0]
    overflow_drops = [0]
    probe_arrivals_s = []
    decisions = {"send_now": 0, "coalesce": 0, "suppress": 0}
    t_start = time.perf_counter_ns()

    def enqueue(pkt):
        with lock:
            if len(queue) >= queue_cap_pkts:
                overflow_drops[0] += 1
                return False
            queue.append((pkt, time.perf_counter_ns()))
            return True

    def echo_server():
        while not stop.is_set():
            try:
                data, addr = server.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            server_rx[0] += 1
            try:
                server.sendto(data, addr)
            except OSError:
                pass

    def receiver():
        while not stop.is_set():
            try:
                data, _ = client.recvfrom(4096)
            except BlockingIOError:
                time.sleep(0.0002)
                continue
            except OSError:
                break
            if len(data) < HDR.size:
                continue
            kind_b, _, send_ns = HDR.unpack(data[:HDR.size])
            now = time.perf_counter_ns()
            with lock:
                if kind_b == b"P":
                    # RTT measured from link-queue enqueue timestamp carried in payload (queue wait + socket round trip)
                    rtt_ms = (now - send_ns) / 1e6
                    rtts_ms.append(rtt_ms)
                    probe_arrivals_s.append((now - t_start) / 1e9)

    srv_thread = threading.Thread(target=echo_server, daemon=True)
    rcv_thread = threading.Thread(target=receiver, daemon=True)
    srv_thread.start()
    rcv_thread.start()

    streams = [
        ("track_state", 1.0 / 200.0, 360, 0.02, 0.35),
        ("video", 1.0 / 80.0, 1400, 0.10, 25.0),
        ("map_delta", 1.0 / 60.0, 640, 0.05, 1.2),
    ]
    last_sent_val = {s[0]: None for s in streams}
    last_sent_t = {s[0]: None for s in streams}
    coalesce_pending = {s[0]: None for s in streams}

    t_end_gen = t_start + int(duration_s * 1e9)
    next_gen = {s[0]: t_start + int(s[1] * 1e9) for s in streams}
    next_probe = t_start
    next_flush = t_start + int(20_000_000)
    next_drain = t_start
    seq = 0
    probe_seq = 0

    # Single sender/drainer loop (avoids cross-thread queue races on link serialization)
    while time.perf_counter_ns() < t_end_gen:
        now = time.perf_counter_ns()

        while now >= next_probe:
            probe_seq += 1
            with lock:
                sent_probes[0] += 1
            pkt = HDR.pack(b"P", probe_seq, now) + b"\x00" * (256 - HDR.size)
            enqueue(pkt)
            next_probe += int(20_000_000)

        for s in streams:
            dc, gper, nbytes, interval_s, thr = s
            while now >= next_gen[dc]:
                t_s = (next_gen[dc] - t_start) / 1e9
                val = 10.0 * math.sin(t_s * 3.1 + len(dc)) + 0.08 * math.sin(t_s * 57.0)
                seq += 1
                if mode == "unthrottled":
                    pkt = HDR.pack(b"B", seq, next_gen[dc]) + b"\x01" * max(0, nbytes - HDR.size)
                    enqueue(pkt)
                else:
                    act = dissemination_decision(dc, last_sent_val[dc], val, last_sent_t[dc], t_s, interval_s, thr)
                    with lock:
                        decisions[act] = decisions.get(act, 0) + 1
                    if act == "send_now":
                        pkt = HDR.pack(b"B", seq, next_gen[dc]) + b"\x02" * max(0, nbytes - HDR.size)
                        if enqueue(pkt):
                            last_sent_val[dc] = val
                            last_sent_t[dc] = t_s
                    elif act == "coalesce":
                        coalesce_pending[dc] = nbytes
                next_gen[dc] += int(gper * 1e9)

        if mode != "unthrottled" and now >= next_flush:
            for dc in list(coalesce_pending):
                nbytes = coalesce_pending[dc]
                if nbytes is not None:
                    seq += 1
                    pkt = HDR.pack(b"B", seq, now) + b"\x03" * max(0, nbytes - HDR.size)
                    if enqueue(pkt):
                        for s in streams:
                            if s[0] == dc:
                                last_sent_t[dc] = (now - t_start) / 1e9
                    coalesce_pending[dc] = None
            next_flush = now + int(20_000_000)

        # Drain link FIFO at link_rate_bps serialization schedule into real UDP socket
        with lock:
            if queue:
                pkt0, _ = queue[0]
                ser_ns = int(len(pkt0) * 8.0 / link_rate_bps * 1e9)
                if now >= next_drain:
                    queue.popleft()
                    try:
                        client.sendto(pkt0, ("127.0.0.1", server_port))
                    except OSError:
                        pass
                    next_drain = now + ser_ns
            else:
                next_drain = now

        time.sleep(0.0002)

    # Stop generation, drain link queue briefly and collect stragglers (0.6 s grace)
    drain_deadline = time.perf_counter_ns() + int(0.6 * 1e9)
    while time.perf_counter_ns() < drain_deadline:
        now = time.perf_counter_ns()
        with lock:
            if queue and now >= next_drain:
                pkt0, _ = queue.popleft()
                ser_ns = int(len(pkt0) * 8.0 / link_rate_bps * 1e9)
                try:
                    client.sendto(pkt0, ("127.0.0.1", server_port))
                except OSError:
                    pass
                next_drain = now + ser_ns
            elif not queue:
                break
        time.sleep(0.0005)

    time.sleep(0.1)
    stop.set()
    srv_thread.join(timeout=1.0)
    rcv_thread.join(timeout=1.0)
    server.close()
    client.close()

    with lock:
        arr = sorted(probe_arrivals_s)
        rtts = list(rtts_ms)
        sent_p = sent_probes[0]
        ovf = overflow_drops[0]
        decisions_copy = dict(decisions)

    gaps = [b - a for a, b in zip(arr, arr[1:])]
    lost = max(0, sent_p - len(rtts))
    max_gap = max(gaps) if gaps else None
    return {
        "scope": "software_udp_loopback_with_token_bucket_model",
        "mode": mode,
        "duration_s": duration_s,
        "link_model": {
            "link_rate_bps": link_rate_bps, "queue_cap_packets": queue_cap_pkts,
            "note": "Sender FIFO queue drained at link_rate_bps byte serialization with finite buffer overflow; dequeued packets traverse a real 127.0.0.1 UDP socket echo pair. RTT includes queue wait + socket round trip.",
        },
        "safety_critical_probes": {
            "offered_rate_hz": 50.0,
            "sent_probes": sent_p,
            "received_echo_probes": len(rtts),
            "loss_rate_total": lost / max(sent_p, 1),
            "rtt_total_ms": {"mean": sum(rtts) / max(len(rtts), 1), "p50": _pct(rtts, 50), "p95": _pct(rtts, 95), "p99": _pct(rtts, 99), "max": max(rtts) if rtts else None},
            "max_interarrival_gap_s": max_gap,
            "p99_interarrival_gap_s": _pct(gaps, 99),
            "connectivity_continuity_target_gap_0p2s_met": (max_gap is not None and max_gap <= 0.2),
        },
        "bulk_traffic": {
            "queue_overflow_drops_total": ovf,
            "coalescing_decisions": decisions_copy if mode != "unthrottled" else None,
            "server_echoed_packets_total": server_rx[0],
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration-s", type=float, default=16.0)
    ap.add_argument("--link-rate-bps", type=int, default=1_500_000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    res = {
        "schema": SCHEMA,
        "evidence_scope": "Software UDP loopback + finite-buffer token-bucket serialization model on localhost. Not physical radio/serial link RTT.",
        "unthrottled": _run_mode("unthrottled", args.duration_s, args.link_rate_bps),
        "coalesced_corroborated": _run_mode("coalesced", args.duration_s, args.link_rate_bps),
        "hmac_sha256_cost_measured_on_host": _hmac_bench(2000),
        "physical_link_status": "not_measured_no_radio_or_serial_peripheral_connected",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    for k in ("unthrottled", "coalesced_corroborated"):
        p = res[k]["safety_critical_probes"]
        mg = p["max_interarrival_gap_s"] or 0.0
        print(f"{k}: loss={p['loss_rate_total']:.2%} p50={p['rtt_total_ms']['p50']:.2f}ms p95={p['rtt_total_ms']['p95']:.2f}ms maxGap={mg:.3f}s contOK={p['connectivity_continuity_target_gap_0p2s_met']}", flush=True)
    print("HMAC:", res["hmac_sha256_cost_measured_on_host"], flush=True)


if __name__ == "__main__":
    main()
