"""Stage 2c: Closed-form 1D wave-impedance bounds (Eqs. 9-11) and three-zone severity lattice."""

from __future__ import annotations

import numpy as np

ORDERED_LATTICE = ("Intact", "Intact/Minor", "Minor", "Minor/Moderate", "Moderate", "Severe")


def reflection_to_impedance_ratio(r_v: float) -> float:
    """Compute local impedance ratio beta = Z2/Z1 from velocity reflection coefficient r_v (Eq. 9)."""
    rv = float(np.clip(r_v, -0.99, 0.99))
    return (1.0 - rv) / (1.0 + rv)


def bulge_recovery_ceiling(trough_depth: float) -> float:
    """Two-way transmission ceiling P_rec = D * (1 - D^2) for a finite concrete bulge (Eq. 10)."""
    d = float(np.clip(trough_depth, 0.0, 0.99))
    return d * (1.0 - d * d)


def check_geometric_decay(amplitudes: list[float], arrival_depths: list[float], cv_tol: float = 0.05) -> bool:
    """Verify equidistant decaying shaft reverberations vs. unattenuated sensor ringing (Eq. 11)."""
    if len(amplitudes) < 2 or len(arrival_depths) < 2:
        return False
    a1 = float(amplitudes[0])
    if a1 <= 1e-6:
        return False
    spacings = np.diff(np.asarray(arrival_depths, dtype=np.float64))
    if np.any(spacings <= 0.0) or (float(np.std(spacings)) / float(np.mean(spacings))) > cv_tol:
        return False
    lo = 0.40 * a1
    hi = min(0.90, a1 + 0.15)
    for ak, ak1 in zip(amplitudes[:-1], amplitudes[1:]):
        if ak <= 1e-6:
            return False
        ratio = float(ak1) / float(ak)
        if not (lo <= ratio <= hi):
            return False
    return True


def assign_zone_grade(
    peak_amp: float,
    peak_depth_m: float,
    pile_length_m: float,
    has_multi_defect: bool = False,
    kappa_toe: float = 1.0,
    snr_toe: float = 5.0,
    gamma_damp: float = 0.022,
) -> tuple[str, float]:
    """Map damping-corrected impedance ratio beta across shallow/middle/deep zones onto G."""
    a_corr = min(0.99, max(0.0, float(peak_amp)) * float(np.exp(gamma_damp * max(0.0, peak_depth_m))))
    beta = reflection_to_impedance_ratio(a_corr)
    shallow_end = max(3.0, 0.20 * pile_length_m)
    mid_end = (2.0 / 3.0) * pile_length_m

    if peak_depth_m <= shallow_end and peak_amp >= 0.80 and snr_toe < 1.8:
        return "Severe", beta
    if beta <= 0.38 or peak_amp >= 0.45 or has_multi_defect:
        return "Moderate", beta
    if 0.38 < beta <= 0.60:
        return ("Minor/Moderate" if peak_depth_m <= shallow_end else "Minor"), beta
    if 0.60 < beta <= 0.82:
        return ("Minor" if peak_depth_m <= mid_end else "Intact/Minor"), beta
    return ("Intact" if kappa_toe >= 1.0 else "Intact/Minor"), beta
