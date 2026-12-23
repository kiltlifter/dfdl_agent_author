#!/usr/bin/env python3
"""Download MAVLink specifications and populate binary sample data under example/.

Designed to run on the host before invoking ``docker run`` (after ``docker build``)
so neither large upstream specifications nor binary ``.bin`` sample captures need to
be committed to git. Uses only the Python standard library.

Usage:
    python3 scripts/setup_mavlink_example.py --clean
    python3 scripts/setup_mavlink_example.py --tlog /path/to/flight.tlog
    python3 scripts/setup_mavlink_example.py --skip-tlog-download
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import struct
import sys
from typing import Iterable
import urllib.error
import urllib.request

SPEC_URLS: dict[str, str] = {
    "serialization.html": "https://mavlink.io/en/guide/serialization.html",
    "minimal.xml": "https://raw.githubusercontent.com/mavlink/mavlink/master/message_definitions/v1.0/minimal.xml",
    "common.xml": "https://raw.githubusercontent.com/mavlink/mavlink/master/message_definitions/v1.0/common.xml",
}

DEFAULT_TLOG_URL = (
    "https://raw.githubusercontent.com/dronekit/dronekit-la-testdata/master/flight.tlog"
)

MAVLINK_V1_MAGIC = 0xFE


@dataclass(frozen=True)
class MavlinkMessageSpec:
    """MAVLink v1 base wire layout metadata for CRC verification and sample synthesis."""

    msgid: int
    name: str
    payload_len: int
    crc_extra: int
    struct_fmt: str  # little-endian struct format matching wire-sorted base fields


# Wire-sorted MAVLink v1 base definitions verified against minimal.xml / common.xml
COVERED_MESSAGES: dict[int, MavlinkMessageSpec] = {
    0: MavlinkMessageSpec(0, "heartbeat", 9, 50, "<IBBBBB"),
    1: MavlinkMessageSpec(1, "sys_status", 31, 124, "<IIIHHhHHHHHHb"),
    2: MavlinkMessageSpec(2, "system_time", 12, 137, "<QI"),
    24: MavlinkMessageSpec(24, "gps_raw_int", 30, 24, "<QiiiHHHHBB"),
    30: MavlinkMessageSpec(30, "attitude", 28, 39, "<Iffffff"),
    33: MavlinkMessageSpec(33, "global_position_int", 28, 104, "<IiiiihhhH"),
    74: MavlinkMessageSpec(74, "vfr_hud", 20, 20, "<ffffhH"),
}


def x25_crc(data: bytes, crc: int = 0xFFFF) -> int:
    """Compute MAVLink X.25 / CRC-16-MCRF4XX checksum."""
    for b in data:
        tmp = b ^ (crc & 0xFF)
        tmp ^= (tmp << 4) & 0xFF
        crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
    return crc


def verify_mavlink_v1_frame(frame: bytes) -> MavlinkMessageSpec | None:
    """Validate magic, length, and CRC-16 (+ CRC_EXTRA) for a covered MAVLink v1 packet."""
    if len(frame) < 8 or frame[0] != MAVLINK_V1_MAGIC:
        return None
    payload_len = frame[1]
    msgid = frame[5]
    spec = COVERED_MESSAGES.get(msgid)
    if spec is None:
        return None
    if payload_len != spec.payload_len or len(frame) != payload_len + 8:
        return None
    crc = x25_crc(frame[1 : 6 + payload_len])
    crc = x25_crc(bytes([spec.crc_extra]), crc)
    wire_crc = struct.unpack_from("<H", frame, 6 + payload_len)[0]
    return spec if crc == wire_crc else None


def build_mavlink_v1_frame(
    spec: MavlinkMessageSpec,
    values: tuple[object, ...],
    *,
    seq: int = 0,
    sysid: int = 1,
    compid: int = 1,
) -> bytes:
    """Encode a spec-compliant, CRC-verified MAVLink v1 binary frame."""
    payload = struct.pack(spec.struct_fmt, *values)
    if len(payload) != spec.payload_len:
        raise ValueError(
            f"{spec.name}: packed payload length {len(payload)} != expected {spec.payload_len}"
        )
    header_body = bytes([spec.payload_len, seq & 0xFF, sysid & 0xFF, compid & 0xFF, spec.msgid])
    crc = x25_crc(header_body + payload)
    crc = x25_crc(bytes([spec.crc_extra]), crc)
    return bytes([MAVLINK_V1_MAGIC]) + header_body + payload + struct.pack("<H", crc)


def extract_v1_frames_from_tlog(
    tlog_bytes: bytes,
    *,
    max_per_type: int = 2,
) -> dict[int, list[bytes]]:
    """Scan a ``.tlog`` stream (8-byte BE timestamp + MAVLink frame) for valid v1 packets."""
    collected: dict[int, list[bytes]] = {msgid: [] for msgid in COVERED_MESSAGES}
    seen_payloads: dict[int, set[bytes]] = {msgid: set() for msgid in COVERED_MESSAGES}
    idx = 0
    total = len(tlog_bytes)

    while idx + 16 <= total:
        # Each .tlog record starts with an 8-byte big-endian microsecond timestamp
        # followed by a MAVLink packet starting with 0xFE (v1) or 0xFD (v2).
        magic = tlog_bytes[idx + 8]
        if magic == MAVLINK_V1_MAGIC:
            payload_len = tlog_bytes[idx + 9]
            frame_end = idx + 8 + payload_len + 8
            if frame_end <= total:
                frame = tlog_bytes[idx + 8 : frame_end]
                spec = verify_mavlink_v1_frame(frame)
                if spec is not None:
                    bucket = collected[spec.msgid]
                    payload = frame[6 : 6 + payload_len]
                    if len(bucket) < max_per_type and payload not in seen_payloads[spec.msgid]:
                        bucket.append(frame)
                        seen_payloads[spec.msgid].add(payload)
                    idx = frame_end
                    if all(len(v) >= max_per_type for v in collected.values()):
                        break
                    continue
        elif magic == 0xFD and idx + 20 <= total:
            # Skip MAVLink v2 frame cleanly if mixed in the .tlog
            payload_len = tlog_bytes[idx + 9]
            incompat_flags = tlog_bytes[idx + 10]
            sig_len = 13 if (incompat_flags & 0x01) else 0
            frame_end = idx + 8 + 10 + payload_len + 2 + sig_len
            if frame_end <= total:
                idx = frame_end
                continue
        idx += 1

    return collected


def build_fallback_samples() -> dict[int, list[bytes]]:
    """Build deterministic, realistic, CRC-verified MAVLink v1 packets for all covered IDs."""
    return {
        0: [
            build_mavlink_v1_frame(
                COVERED_MESSAGES[0],
                (0, 2, 3, 81, 4, 3),  # QUADROTOR, ARDUPILOTMEGA, ARMED/GUIDED, ACTIVE, v3
                seq=1,
            )
        ],
        1: [
            build_mavlink_v1_frame(
                COVERED_MESSAGES[1],
                (0x0003FC2F, 0x0003FC2F, 0x0003FC2F, 345, 11850, 1250, 0, 0, 0, 0, 0, 0, 82),
                seq=2,
            )
        ],
        2: [
            build_mavlink_v1_frame(
                COVERED_MESSAGES[2],
                (1700000000123456, 42500),
                seq=3,
            )
        ],
        24: [
            build_mavlink_v1_frame(
                COVERED_MESSAGES[24],
                (1700000000500000, 374220000, -1220840000, 12500, 120, 180, 520, 18000, 3, 11),
                seq=4,
            )
        ],
        30: [
            build_mavlink_v1_frame(
                COVERED_MESSAGES[30],
                (42600, -0.045, 0.082, 1.5707964, 0.012, -0.008, 0.003),
                seq=5,
            )
        ],
        33: [
            build_mavlink_v1_frame(
                COVERED_MESSAGES[33],
                (42700, 374220000, -1220840000, 15200, 3200, 450, -120, -35, 18050),
                seq=6,
            )
        ],
        74: [
            build_mavlink_v1_frame(
                COVERED_MESSAGES[74],
                (12.5, 11.8, 32.4, -0.75, 180, 55),
                seq=7,
            )
        ],
    }


def _download_bytes(url: str, *, timeout: int = 30) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "dfdl_agent_author/setup_mavlink_example"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return resp.read()


def _clean_directory(directory: Path, *, keep_names: Iterable[str] = ()) -> None:
    keep = set(keep_names)
    if not directory.is_dir():
        return
    for child in directory.iterdir():
        if child.name in keep:
            continue
        if child.is_file() or child.is_symlink():
            child.unlink()


def populate_specs(specs_dir: Path, *, clean: bool = False, timeout: int = 30) -> list[Path]:
    """Download official MAVLink serialization & XML specification files."""
    specs_dir.mkdir(parents=True, exist_ok=True)
    if clean:
        _clean_directory(specs_dir)

    written: list[Path] = []
    for filename, url in SPEC_URLS.items():
        print(f"[specs] Downloading {filename} from {url} ...")
        data = _download_bytes(url, timeout=timeout)
        dest = specs_dir / filename
        dest.write_bytes(data)
        print(f"        -> {dest} ({len(data):,} bytes)")
        written.append(dest)
    return written


def populate_samples(
    samples_dir: Path,
    *,
    clean: bool = False,
    tlog_path: Path | None = None,
    tlog_url: str | None = DEFAULT_TLOG_URL,
    max_per_type: int = 2,
    timeout: int = 30,
) -> list[Path]:
    """Populate ``samples_dir`` with CRC-verified raw MAVLink v1 ``.bin`` frames."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    if clean:
        _clean_directory(samples_dir)

    extracted: dict[int, list[bytes]] = {msgid: [] for msgid in COVERED_MESSAGES}
    tlog_bytes: bytes | None = None

    if tlog_path is not None:
        print(f"[samples] Reading local .tlog: {tlog_path}")
        tlog_bytes = tlog_path.read_bytes()
    elif tlog_url:
        try:
            print(f"[samples] Downloading public .tlog from {tlog_url} ...")
            tlog_bytes = _download_bytes(tlog_url, timeout=timeout)
            print(f"          Downloaded {len(tlog_bytes):,} bytes")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(
                f"[warn] Could not download {tlog_url} ({exc}); "
                "falling back to synthesized CRC-verified MAVLink v1 samples.",
                file=sys.stderr,
            )

    if tlog_bytes:
        extracted = extract_v1_frames_from_tlog(tlog_bytes, max_per_type=max_per_type)
        found_summary = ", ".join(
            f"{COVERED_MESSAGES[mid].name}={len(frames)}"
            for mid, frames in sorted(extracted.items())
            if frames
        )
        print(f"[samples] Extracted real frames from .tlog: {found_summary or '(none)'}")

    fallbacks = build_fallback_samples()
    written: list[Path] = []
    for msgid, spec in sorted(COVERED_MESSAGES.items()):
        frames = extracted.get(msgid) or []
        source_tag = "tlog"
        if not frames:
            frames = fallbacks[msgid][:max_per_type]
            source_tag = "synth"
        for idx, frame in enumerate(frames, start=1):
            if verify_mavlink_v1_frame(frame) is None:
                raise RuntimeError(f"Generated/extracted frame failed CRC check for {spec.name}")
            out_path = samples_dir / f"{msgid:02d}_{spec.name}_{idx:02d}.bin"
            out_path.write_bytes(frame)
            print(f"        -> {out_path} ({len(frame)} bytes, source={source_tag})")
            written.append(out_path)

    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Populate example/specs and example/samples for the MAVLink v1 DFDL example."
    )
    parser.add_argument(
        "--example-dir",
        type=Path,
        default=Path("example"),
        help="Target example directory (default: example).",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove pre-existing files from example/specs and example/samples before populating.",
    )
    parser.add_argument(
        "--max-per-type",
        type=int,
        default=2,
        help="Maximum .bin sample frames to write per covered MAVLink message ID (default: 2).",
    )
    parser.add_argument(
        "--tlog",
        type=Path,
        default=None,
        help="Optional local .tlog file to extract real MAVLink v1 frames from.",
    )
    parser.add_argument(
        "--tlog-url",
        type=str,
        default=DEFAULT_TLOG_URL,
        help="Remote .tlog URL to download real flight frames from.",
    )
    parser.add_argument(
        "--skip-tlog-download",
        action="store_true",
        help="Skip downloading remote .tlog and generate CRC-verified MAVLink v1 .bin samples locally.",
    )
    parser.add_argument(
        "--skip-specs",
        action="store_true",
        help="Skip downloading specification files into example/specs.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="HTTP download timeout in seconds (default: 30).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    example_dir: Path = args.example_dir
    specs_dir = example_dir / "specs"
    samples_dir = example_dir / "samples"
    build_dir = example_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_specs:
        populate_specs(specs_dir, clean=args.clean, timeout=args.timeout)

    populate_samples(
        samples_dir,
        clean=args.clean,
        tlog_path=args.tlog,
        tlog_url=None if args.skip_tlog_download else args.tlog_url,
        max_per_type=max(1, args.max_per_type),
        timeout=args.timeout,
    )

    print(
        "\nReady! Run the containerized agent with:\n"
        "  docker run --rm -it \\\n"
        "    --env-file .env \\\n"
        "    -e DAFFODIL_BIN=/opt/daffodil/bin/daffodil \\\n"
        f"    -v \"$(pwd)/{build_dir.as_posix()}:/app/build:z\" \\\n"
        f"    -v \"$(pwd)/{(example_dir / 'prompt').as_posix()}:/app/example/prompt:ro,z\" \\\n"
        f"    -v \"$(pwd)/{specs_dir.as_posix()}:/app/example/specs:ro,z\" \\\n"
        f"    -v \"$(pwd)/{samples_dir.as_posix()}:/app/example/samples:ro,z\" \\\n"
        "    -v \"$(pwd)/data/index:/app/data/index:ro,z\" \\\n"
        "    dfdl-agent-author:latest \\\n"
        "    --spec-file /app/example/prompt/MAVLINK_DFDL.md \\\n"
        "    --docs-dir /app/example/specs \\\n"
        "    --root-element MAVLinkPacket \\\n"
        "    --test-data-dir /app/example/samples \\\n"
        "    --roundtrip-test-data \\\n"
        "    --max-iterations 5"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
