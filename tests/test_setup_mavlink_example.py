"""Unit tests for scripts/setup_mavlink_example.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import struct
import sys

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "setup_mavlink_example.py"
_SPEC = importlib.util.spec_from_file_location("setup_mavlink_example", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
mod = importlib.util.module_from_spec(_SPEC)
sys.modules["setup_mavlink_example"] = mod
_SPEC.loader.exec_module(mod)


def test_fallback_samples_cover_all_messages_and_pass_crc() -> None:
    fallbacks = mod.build_fallback_samples()
    assert set(fallbacks.keys()) == set(mod.COVERED_MESSAGES.keys())
    for msgid, frames in fallbacks.items():
        assert len(frames) >= 1
        spec = mod.COVERED_MESSAGES[msgid]
        for frame in frames:
            assert frame[0] == mod.MAVLINK_V1_MAGIC
            assert len(frame) == spec.payload_len + 8
            verified = mod.verify_mavlink_v1_frame(frame)
            assert verified == spec


def test_extract_v1_frames_from_tlog_strips_timestamp_and_rejects_corrupt_crc() -> None:
    good_hb = mod.build_mavlink_v1_frame(mod.COVERED_MESSAGES[0], (0, 2, 3, 81, 4, 3), seq=1)
    good_att = mod.build_mavlink_v1_frame(
        mod.COVERED_MESSAGES[30], (1000, 0.1, -0.2, 1.5, 0.01, 0.02, 0.03), seq=2
    )
    # Corrupt last checksum byte on a third frame
    bad_hb = good_hb[:-1] + bytes([good_hb[-1] ^ 0xFF])
    # Also include a MAVLink v2 frame (0xFD) to ensure parser skips it cleanly
    v2_frame = bytes([0xFD, 4, 0, 0, 3, 1, 1, 0, 0, 0]) + b"\x01\x02\x03\x04\xaa\xbb"

    ts = struct.pack(">Q", 1700000000000000)
    tlog = ts + bad_hb + ts + v2_frame + ts + good_hb + ts + good_att

    extracted = mod.extract_v1_frames_from_tlog(tlog, max_per_type=2)
    assert extracted[0] == [good_hb]
    assert extracted[30] == [good_att]
    assert extracted[74] == []


def test_cli_offline_populates_samples_and_cleans_stale_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex_dir = tmp_path / "example"
    (ex_dir / "specs").mkdir(parents=True)
    (ex_dir / "samples").mkdir(parents=True)
    stale_spec = ex_dir / "specs" / "old.pdf"
    stale_spec.write_bytes(b"stale")
    stale_sample = ex_dir / "samples" / "old.txt"
    stale_sample.write_text("stale", encoding="utf-8")

    monkeypatch.setattr(mod, "_download_bytes", lambda url, timeout=30: f"content:{url}".encode())

    rc = mod.main(
        [
            "--example-dir",
            str(ex_dir),
            "--clean",
            "--skip-tlog-download",
            "--max-per-type",
            "1",
        ]
    )
    assert rc == 0
    assert not stale_spec.exists()
    assert not stale_sample.exists()
    assert (ex_dir / "specs" / "serialization.html").is_file()
    assert (ex_dir / "specs" / "minimal.xml").is_file()
    assert (ex_dir / "specs" / "common.xml").is_file()

    bins = sorted((ex_dir / "samples").glob("*.bin"))
    assert len(bins) == len(mod.COVERED_MESSAGES)
    for bfile in bins:
        assert mod.verify_mavlink_v1_frame(bfile.read_bytes()) is not None
