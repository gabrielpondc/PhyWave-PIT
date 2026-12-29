"""Stage 1: Gain-invariant 1x canonical velocity standardization (Eq. 1)."""

from __future__ import annotations

import numpy as np


def normalize_trace_1x(
    velocity: np.ndarray,
    sampling_rate_hz: float,
    wave_speed_m_s: float = 3800.0,
    onset_index: int = 0,
    incident_search_s: float = 0.0018,
    polarity_sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a single hammer-blow velocity trace to dimensionless 1x depth domain.

    Implements Eq. (1):
        v_tilde(t) = s_h * (v_h(t) - b_h) / a_h
        z_h(t)     = c * (t - T_1^(h)) / 2
    """
    v = np.asarray(velocity, dtype=np.float64)
    z0 = max(0, int(onset_index))
    baseline = float(np.median(v[:z0])) if z0 >= 8 else 0.0
    v_corr = v - baseline

    win_end = min(len(v_corr), z0 + max(12, int(incident_search_s * sampling_rate_hz)))
    pk_rel = int(np.argmax(np.abs(v_corr[z0:win_end]))) if win_end > z0 else 0
    pk_idx = z0 + pk_rel
    amp = float(v_corr[pk_idx])
    if abs(amp) < 1e-12:
        raise ValueError("Incident amplitude is near zero; cannot normalize trace.")

    v_norm = (float(polarity_sign) * v_corr) / amp
    t_s = (np.arange(len(v_norm), dtype=np.float64) - pk_idx) / float(sampling_rate_hz)
    z_m = 0.5 * float(wave_speed_m_s) * t_s
    return z_m, v_norm


def resample_to_depth_grid(
    z_m: np.ndarray,
    v_norm: np.ndarray,
    z_grid: np.ndarray,
) -> np.ndarray:
    """Resample a normalized trace onto a common apparent depth grid (no tail clamping)."""
    return np.interp(z_grid, z_m, v_norm, left=0.0, right=0.0)
