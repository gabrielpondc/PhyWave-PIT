"""Unified anonymized multi-format parsers for PhyWave-PIT Open Release (v2).

Each parser reads a de-identified, vendor-neutral container matching the physical
channel encoding of Ecosystems V1--V5:
  - V1 (.rui): Calibrated acceleration streams -> baseline removal + integration
  - V2 (.sss): Multi-subfile floating-point velocity captures
  - V3 (.zit): Gain-table + tag-length-value (TLV) quantized acceleration streams
  - V4 (.prt): Native floating-point velocity stream container (plus XML support)
  - V5 (.dt) : Delta-encoded uncalibrated ADC counts -> cumulative decode + integrate
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np

SUPPORTED_EXTENSIONS = (".rui", ".sss", ".zit", ".prt", ".xml", ".dt", ".dts")


@dataclass
class ParsedPileRecord:
    sample_id: str
    vendor_code: str
    extension: str
    encoding: str
    design_length_m: float
    wave_speed_m_s: float
    rep_blow_idx: int
    depth_m: np.ndarray        # shape (N,)
    velocity_1x: np.ndarray    # shape (M, N)


def _integrate_to_velocity(accel: np.ndarray, dz: float, c_spd: float) -> np.ndarray:
    """Integrate acceleration trace along apparent depth back to particle velocity."""
    dt = (2.0 * dz) / max(1.0, c_spd)
    # Remove trace DC offset so numerical integration produces zero linear drift
    a = accel - float(np.mean(accel))
    v = np.zeros_like(a, dtype=np.float64)
    if len(a) > 1:
        v[1:] = np.cumsum(0.5 * (a[:-1] + a[1:]) * dt)
    # Re-anchor pre-trigger baseline to 0
    v -= float(np.median(v[: min(8, len(v))]))
    return v


def _normalize_1x(v: np.ndarray, depth_m: np.ndarray) -> np.ndarray:
    inc = (depth_m >= -1.0) & (depth_m <= 1.5)
    if np.any(inc):
        pk = float(v[inc][int(np.argmax(np.abs(v[inc])))])
    else:
        pk = float(v[int(np.argmax(np.abs(v)))])
    if abs(pk) < 1e-12:
        return v
    return v / pk


def _read_str_f32_header(buf: bytes) -> tuple[str, float, float, int, int, int, int]:
    """Read common anonymized header: magic(8), sample_id(16), L(f32), c(f32), M(u16), N(u32), rep(u16)."""
    _, sid_b, L, c_spd, n_blows, n_pts, rep_idx = struct.unpack_from("<8s16sffHIH", buf, 0)
    sid = sid_b.split(b"\x00", 1)[0].decode("ascii", errors="ignore")
    return sid, float(L), float(c_spd), int(n_blows), int(n_pts), int(rep_idx), struct.calcsize("<8s16sffHIH")


def parse_v1_rui(path: Path) -> ParsedPileRecord:
    """V1 (.rui): Calibrated acceleration stream -> baseline removal & integration."""
    buf = path.read_bytes()
    sid, L, c_spd, m, n, rep, off = _read_str_f32_header(buf)
    depth_m = np.frombuffer(buf, dtype="<f4", count=n, offset=off).astype(np.float64)
    off += 4 * n
    acc = np.frombuffer(buf, dtype="<f4", count=m * n, offset=off).astype(np.float64).reshape(m, n)
    dz = float(depth_m[1] - depth_m[0]) if n > 1 else 0.05
    vel = np.stack([_normalize_1x(_integrate_to_velocity(acc[i], dz, c_spd), depth_m) for i in range(m)], axis=0)
    return ParsedPileRecord(sid, "V1", ".rui", "calibrated_accel", L, c_spd, rep, depth_m, vel)


def parse_v2_sss(path: Path) -> ParsedPileRecord:
    """V2 (.sss): Multi-subfile native velocity record."""
    buf = path.read_bytes()
    sid, L, c_spd, m, n, rep, off = _read_str_f32_header(buf)
    depth_m = np.frombuffer(buf, dtype="<f4", count=n, offset=off).astype(np.float64)
    off += 4 * n
    vel = np.frombuffer(buf, dtype="<f4", count=m * n, offset=off).astype(np.float64).reshape(m, n)
    vel = np.stack([_normalize_1x(vel[i], depth_m) for i in range(m)], axis=0)
    return ParsedPileRecord(sid, "V2", ".sss", "multi_subfile_velocity", L, c_spd, rep, depth_m, vel)


def parse_v3_zit(path: Path) -> ParsedPileRecord:
    """V3 (.zit): Gain-table quantized acceleration packed in Tag-Length-Value (TLV) chunks."""
    buf = path.read_bytes()
    sid, L, c_spd, m, n, rep, off = _read_str_f32_header(buf)
    depth_m = np.zeros(n, dtype=np.float64)
    acc = np.zeros((m, n), dtype=np.float64)
    gains = np.ones(m, dtype=np.float64)

    while off + 6 <= len(buf):
        tag, length = struct.unpack_from("<HI", buf, off)
        off += 6
        payload = buf[off : off + length]
        off += length
        if tag == 0x0001:  # depth grid
            depth_m = np.frombuffer(payload, dtype="<f4").astype(np.float64)
        elif tag == 0x0002:  # per-blow gain table
            gains = np.frombuffer(payload, dtype="<f4").astype(np.float64)
        elif 0x0100 <= tag < 0x0100 + m:  # int16 quantized blow acceleration
            b_idx = tag - 0x0100
            q = np.frombuffer(payload, dtype="<i2").astype(np.float64)
            acc[b_idx, : len(q)] = q / max(1e-12, float(gains[b_idx]))

    dz = float(depth_m[1] - depth_m[0]) if n > 1 else 0.05
    vel = np.stack([_normalize_1x(_integrate_to_velocity(acc[i], dz, c_spd), depth_m) for i in range(m)], axis=0)
    return ParsedPileRecord(sid, "V3", ".zit", "gain_table_tlv_accel", L, c_spd, rep, depth_m, vel)


def parse_v4_prt(path: Path) -> ParsedPileRecord:
    """V4 (.prt): Native floating-point velocity container."""
    buf = path.read_bytes()
    sid, L, c_spd, m, n, rep, off = _read_str_f32_header(buf)
    depth_m = np.frombuffer(buf, dtype="<f4", count=n, offset=off).astype(np.float64)
    off += 4 * n
    vel = np.frombuffer(buf, dtype="<f4", count=m * n, offset=off).astype(np.float64).reshape(m, n)
    vel = np.stack([_normalize_1x(vel[i], depth_m) for i in range(m)], axis=0)
    return ParsedPileRecord(sid, "V4", ".prt", "float_velocity", L, c_spd, rep, depth_m, vel)


def parse_v4_xml(path: Path) -> ParsedPileRecord:
    """V4 (.xml): Structured XML floating-point velocity export."""
    root = ET.parse(path).getroot()
    sid = str(root.attrib["sample_id"])
    L = float(root.attrib["design_length_m"])
    c_spd = float(root.attrib["wave_speed_m_s"])
    rep = int(root.attrib["rep_blow_idx"])
    depth_m = np.fromstring(root.findtext("depth_m") or "", sep=",", dtype=np.float64)
    blows = [
        np.fromstring(el.text or "", sep=",", dtype=np.float64)
        for el in root.findall("./blows/blow")
    ]
    vel = np.stack([_normalize_1x(b, depth_m) for b in blows], axis=0)
    return ParsedPileRecord(sid, "V4", ".xml", "structured_xml_velocity", L, c_spd, rep, depth_m, vel)


def parse_v5_dt(path: Path) -> ParsedPileRecord:
    """V5 (.dt/.dts): Delta-encoded uncalibrated ADC counts -> cumsum + detrend + normalize."""
    buf = path.read_bytes()
    sid, L, c_spd, m, n, rep, off = _read_str_f32_header(buf)
    depth_m = np.frombuffer(buf, dtype="<f4", count=n, offset=off).astype(np.float64)
    off += 4 * n
    vel_list = []
    for _ in range(m):
        (scale,) = struct.unpack_from("<f", buf, off)
        off += 4
        deltas = np.frombuffer(buf, dtype="<i2", count=n, offset=off).astype(np.float64)
        off += 2 * n
        adc = np.cumsum(deltas) / max(1e-12, float(scale))
        vel_list.append(_normalize_1x(adc, depth_m))
    return ParsedPileRecord(sid, "V5", path.suffix.lower(), "delta_encoded_adc", L, c_spd, rep, depth_m, np.stack(vel_list, axis=0))


def parse_pile_file(path: str | Path) -> ParsedPileRecord:
    """Dispatch parser by native ecosystem file extension."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".rui":
        return parse_v1_rui(p)
    if ext == ".sss":
        return parse_v2_sss(p)
    if ext == ".zit":
        return parse_v3_zit(p)
    if ext == ".prt":
        return parse_v4_prt(p)
    if ext == ".xml":
        return parse_v4_xml(p)
    if ext in (".dt", ".dts"):
        return parse_v5_dt(p)
    raise ValueError(f"Unsupported extension '{ext}'. Supported: {SUPPORTED_EXTENSIONS}")
