"""Test: DataLink broadcast/receive init, round trip, malformed data handling."""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from comms.datalink import DataLink


def run_tests():
    results = []

    # Test 1: Broadcaster initializes without error
    try:
        broadcaster = DataLink(role="broadcast", port=15550)
        results.append(("DataLink broadcaster initializes", True))
    except Exception as e:
        results.append(("DataLink broadcaster initializes", False, str(e)))
        _print_results(results)
        return

    # Test 2: Receiver initializes without error
    try:
        receiver = DataLink(role="receive", port=15551)
        results.append(("DataLink receiver initializes", True))
    except Exception as e:
        results.append(("DataLink receiver initializes", False, str(e)))
        broadcaster.close()
        _print_results(results)
        return

    # Test 3: Send doesn't crash (full round-trip requires two processes — verify no-crash)
    try:
        track = {
            "detected": True,
            "position_estimate": (5.0, 3.0, 7.0),
            "velocity": (1.0, -0.5, 0.2),
            "snr": 20.0,
        }
        broadcaster.send_track(track)
        results.append(("Send track completes without error", True))
    except Exception as e:
        results.append(("Send track completes without error", False, str(e)))

    # Test 4: Malformed data handled gracefully
    try:
        broadcaster.send_track({})
        broadcaster.send_track({"detected": False})
        broadcaster.send_track(None)
    except Exception as e:
        results.append(("Malformed data handled gracefully", False, str(e)))
    else:
        results.append(("Malformed data handled gracefully", True))

    broadcaster.close()
    receiver.close()
    _print_results(results)
    return results


def test_datalink_initialization_send_and_malformed_data():
    results = run_tests()
    assert results
    assert all(item[1] for item in results), results


class _FakeMessage:
    lat = 430000000
    lon = -790000000
    alt = 7000
    vx = 100
    vy = -50
    vz = 20


class _FakeReceiveConnection:
    def __init__(self):
        self.fail = False
        self.message = _FakeMessage()

    def recv_match(self, **_kwargs):
        if self.fail:
            raise OSError("injected receive failure")
        return self.message


def _receiver(conn):
    link = DataLink.__new__(DataLink)
    link._conn = conn
    link._last_track = None
    link._last_receive_error = None
    link._last_receive_error_log = 0.0
    return link


def test_receive_failure_marks_previous_track_as_coasted_and_recovers():
    conn = _FakeReceiveConnection()
    link = _receiver(conn)
    fresh = link.receive_track()
    assert fresh["coasted"] is False
    assert fresh["stale"] is False
    assert fresh["receive_error"] is None

    conn.fail = True
    coasted = link.receive_track()
    assert coasted is not fresh
    assert coasted["timestamp"] == fresh["timestamp"]
    assert coasted["coasted"] is True
    assert coasted["stale"] is True
    assert "injected receive failure" in coasted["receive_error"]

    conn.fail = False
    recovered = link.receive_track()
    assert recovered["coasted"] is False
    assert recovered["stale"] is False
    assert recovered["receive_error"] is None


def test_receive_failure_without_track_returns_none_and_rate_limits_log(capsys):
    conn = _FakeReceiveConnection()
    conn.fail = True
    link = _receiver(conn)

    assert link.receive_track() is None
    assert link.receive_track() is None

    output = capsys.readouterr().out
    assert output.count("receive_track failed") == 1
    assert "no track available" in output


def _print_results(results):
    print("\n=== test_datalink.py ===")
    for item in results:
        name, passed = item[0], item[1]
        detail = item[2] if len(item) > 2 else ""
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}" + (f" ({detail})" if detail else ""))


if __name__ == "__main__":
    run_tests()
