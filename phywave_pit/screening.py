"""Stage 2a: Multi-blow quality screening, cosine clustering (Eq. 2), and toe calibration (Eq. 3)."""

from __future__ import annotations

import numpy as np


def evaluate_validity_gates(
    z_m: np.ndarray,
    v_1x: np.ndarray,
    design_length_m: float,
    dead_std_tol: float = 1e-3,
    rebound_cap: float = 1.0,
    tail_cap: float = 0.45,
    baseline_cap: float = 0.35,
) -> dict[str, bool]:
    """Evaluate physical invalidity gates G0..G4 on one normalized 1x blow trace."""
    post = z_m >= max(1.0, 0.08 * design_length_m)
    tail = z_m >= max(design_length_m * 0.75, z_m[-1] - 2.0)
    post_v = v_1x[post] if np.any(post) else v_1x
    tail_v = v_1x[tail] if np.any(tail) else v_1x

    g0_dead = float(np.std(v_1x)) < dead_std_tol
    g1_rebound = float(np.max(np.abs(post_v))) >= rebound_cap
    g2_ringing = float(np.std(tail_v)) >= tail_cap
    g3_drift = abs(float(np.median(tail_v))) >= baseline_cap
    # Simple double-hit indicator: second near-incident positive peak > 0.65 within 0.35..1.1 m
    inc2 = (z_m >= 0.35) & (z_m <= 1.10)
    g4_double = bool(np.any(inc2) and float(np.max(v_1x[inc2])) >= 0.65)
    return {
        "G0_dead": g0_dead,
        "G1_rebound": g1_rebound,
        "G2_ringing": g2_ringing,
        "G3_drift": g3_drift,
        "G4_double_hit": g4_double,
        "passed": not (g0_dead or g1_rebound or g2_ringing or g3_drift or g4_double),
    }


def score_cluster(mean_quality: float, mean_coherence: float, cluster_size: int, total_valid: int) -> float:
    """Compute cluster selection score J(G) (Eq. 2)."""
    support = float(cluster_size) / max(1, int(total_valid))
    return 0.35 * mean_quality + 0.30 * (0.5 * (1.0 + mean_coherence)) + 0.35 * support


def select_medoid_blow(traces_1x: np.ndarray, z_m: np.ndarray, design_length_m: float) -> tuple[int, float]:
    """Select the most coherent medoid blow h* over [0, 1.25 * L] using cosine similarity."""
    mask = (z_m >= 0.0) & (z_m <= min(float(z_m[-1]), 1.25 * design_length_m))
    X = traces_1x[:, mask] if np.any(mask) else traces_1x
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    Xn = X / norms
    sim = Xn @ Xn.T
    mean_sim = np.mean(sim, axis=1)
    medoid_idx = int(np.argmax(mean_sim))
    return medoid_idx, float(mean_sim[medoid_idx])


def compute_toe_credibility(
    snr_toe: float,
    calibrated_speed_m_s: float,
    has_periodic_multi_defect: bool,
    gamma_toe: float = 3.0,
    c_min: float = 3500.0,
    c_max: float = 4500.0,
) -> float:
    """Compute binary pile-toe credibility indicator kappa_toe (Eq. 3)."""
    ok_snr = snr_toe >= gamma_toe
    ok_speed = c_min < calibrated_speed_m_s < c_max
    ok_mult = not has_periodic_multi_defect
    return 1.0 if (ok_snr and ok_speed and ok_mult) else 0.0
