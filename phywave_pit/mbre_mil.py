"""Stage 2b: Polarity-paired consistency (Eqs. 4-5), weakly supervised MIL (Eqs. 6-7), and fusion (Eq. 8)."""

from __future__ import annotations

import numpy as np


def polarity_paired_score(
    z_m: np.ndarray,
    amp_same: np.ndarray,
    amp_lead_opp: np.ndarray,
    amp_uncoupled: np.ndarray,
    raw_retention: np.ndarray,
    bulge_pair: np.ndarray,
    pile_length_m: float,
    lam: float = 0.75,
    alpha: float = 0.30,
) -> tuple[float, float]:
    """Compute depth-compensated cross-blow consistency probability p_r (Eqs. 4-5)."""
    d1 = np.maximum(amp_same - lam * np.maximum(bulge_pair, 0.70 * amp_lead_opp), 0.0)
    d2 = np.maximum(amp_uncoupled - lam * bulge_pair, 0.0)
    u = np.exp(alpha * z_m / max(1.0, pile_length_m)) * (0.52 * d1 + 0.32 * d2 + 0.16 * raw_retention)
    u_max = float(np.max(u)) if len(u) else 0.0
    z_star = float(z_m[int(np.argmax(u))]) if len(u) else 0.0
    p_r = u_max / (0.10 + u_max)
    return p_r, z_star


def mil_bag_log_odds(
    instances: np.ndarray,
    weights: np.ndarray,
    theta: np.ndarray,
    bias: float = 0.0,
    temperature: float = 0.47,
) -> tuple[float, int]:
    """Temperature-scaled log-sum-exp MIL bag pooling (Eq. 6)."""
    logits = (instances @ theta) / temperature
    m = float(np.max(logits))
    w = np.maximum(weights, 1e-12)
    lse = m + float(np.log(np.sum(w * np.exp(logits - m)) / np.sum(w)))
    ell_p = temperature * lse + float(bias)
    top_idx = int(np.argmax(instances @ theta))
    return ell_p, top_idx


def fuse_mbre_log_odds(
    p_r: float,
    p_t: float,
    p_e: float,
    tau: tuple[float, float, float] = (0.5, 0.5, 0.5),
    iqr: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """Calibrated three-branch log-odds fusion (Eq. 8)."""
    def logit(p: float) -> float:
        pc = float(np.clip(p, 1e-6, 1.0 - 1e-6))
        return float(np.log(pc / (1.0 - pc)))

    m = [(logit(p) - logit(t)) / max(q, 0.24) for p, t, q in zip((p_r, p_t, p_e), tau, iqr)]
    f = 0.55 * max(m[0], m[1]) + 0.45 * m[2]
    return float(1.0 / (1.0 + np.exp(-f)))
